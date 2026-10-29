"""Funcao de aptidao (fitness).

    fitness(s, h) = BA_cv(s, h) - alpha * (|s| / d)

onde s e a mascara binaria de variaveis, h o vetor de hiperparametros em
[0,1]^k, BA_cv a acuracia balanceada media em validacao cruzada estratificada
sobre o conjunto de TREINO, |s| o numero de variaveis ativas e d o total.

Tres cuidados que a implementacao ingenua esquece:

1. O conjunto de teste nunca aparece aqui. O otimizador so ve o treino.
2. Cache: metaheuristicas reavaliam a mesma solucao o tempo todo por causa do
   elitismo. Cache hit nao consome orcamento.
3. Solucoes invalidas (nenhuma variavel ativa, treino que estoura) retornam o
   pior valor possivel em vez de derrubar um experimento de horas.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, get_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .budget import Budget, BudgetExhausted
from .modeling import apply_mask, build_pipeline

logger = logging.getLogger(__name__)

WORST_FITNESS = -1.0

# Arredondamento usado na chave do cache. Duas particulas do PSO a 1e-9 de
# distancia produzem o mesmo modelo; tratar como solucoes distintas so
# desperdicaria orcamento.
CACHE_PRECISION = 4


class FitnessFunction:
    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        space,
        budget: Budget,
        seed: int,
        alpha: float = 0.01,
        cv_folds: int | None = None,
        metric: str = "balanced_accuracy",
    ):
        self.X_train = X_train
        self.y_train = np.asarray(y_train)
        self.space = space
        self.budget = budget
        self.seed = seed
        self.alpha = alpha
        # Folds adaptativos: 3 em bases grandes, 5 nas demais. Uma avaliacao
        # com 5 folds em 15 mil amostras custa caro demais para um orcamento de
        # centenas de avaliacoes. A regra vale para TODOS os metodos, senao a
        # comparacao deixaria de ser pareada.
        self.cv_folds = cv_folds or (3 if len(X_train) > 5000 else 5)
        self.metric = metric
        self.n_features = X_train.shape[1]

        self._cache: dict[tuple, float] = {}
        self.history: list[dict] = []
        self.best_fitness = -np.inf
        self.best_solution: tuple[np.ndarray, np.ndarray] | None = None

    # -- chave de cache ----------------------------------------------------
    def _key(self, mask: np.ndarray, h: np.ndarray) -> tuple:
        return (
            tuple(mask.astype(np.int8).tolist()),
            tuple(np.round(h, CACHE_PRECISION).tolist()),
        )

    # -- avaliacao ---------------------------------------------------------
    def __call__(self, mask: np.ndarray, h: np.ndarray) -> float:
        mask = np.asarray(mask).astype(bool)
        h = np.asarray(h, dtype=float)

        key = self._key(mask, h)
        if key in self._cache:
            self.budget.register_cache_hit()
            return self._cache[key]

        # Solucao degenerada: o GA vai gerar isso, e garantido.
        if mask.sum() == 0:
            self._cache[key] = WORST_FITNESS
            return WORST_FITNESS

        # Levanta BudgetExhausted se nao houver saldo. O otimizador captura.
        self.budget.spend(1)

        model_name = self.space.decode(h)[0]
        score = self._cross_validate(mask, h)
        penalty = self.alpha * (mask.sum() / self.n_features)
        value = score - penalty

        self._cache[key] = value
        self._record(mask, h, score, value, model_name)
        return value

    def _cross_validate(self, mask: np.ndarray, h: np.ndarray) -> float:
        model_name, params = self.space.decode(h)
        X_sub = apply_mask(self.X_train, mask)
        try:
            pipeline = build_pipeline(X_sub, model_name, params, self.seed)
            cv = StratifiedKFold(
                n_splits=self.cv_folds, shuffle=True, random_state=self.seed
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(
                    pipeline, X_sub, self.y_train, cv=cv, scoring=self.metric
                )
            return float(np.mean(scores))
        except Exception as exc:  # noqa: BLE001 - queremos capturar tudo aqui
            logger.warning("avaliacao falhou (%s): %s", type(exc).__name__, exc)
            return WORST_FITNESS

    def _record(
        self, mask: np.ndarray, h: np.ndarray, score: float, value: float,
        model_name: str
    ) -> None:
        improved = value > self.best_fitness
        if improved:
            self.best_fitness = value
            self.best_solution = (mask.copy(), h.copy())
        self.history.append(
            {
                "evaluation": self.budget.used,
                "cv_score": score,
                "fitness": value,
                "n_features": int(mask.sum()),
                "model": model_name,
                "best_so_far": self.best_fitness,
            }
        )

    # -- modelo final ------------------------------------------------------
    def fit_final(self, mask: np.ndarray | None = None,
                  h: np.ndarray | None = None):
        """Ajusta o pipeline da melhor solucao sobre o conjunto de TREINO
        completo e devolve (pipeline, nome_do_modelo, hiperparametros).

        E o modelo que o usuario leva embora: o mesmo objeto avaliado no
        holdout, exportavel com `--export-model`. Nao consome orcamento --
        a busca ja terminou quando este metodo e chamado.
        """
        if mask is None or h is None:
            if self.best_solution is None:
                raise RuntimeError("nenhuma solucao avaliada")
            mask, h = self.best_solution

        mask = np.asarray(mask).astype(bool)
        model_name, params = self.space.decode(np.asarray(h, dtype=float))
        X_tr = apply_mask(self.X_train, mask)

        pipeline = build_pipeline(X_tr, model_name, params, self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_tr, self.y_train)
        return pipeline, model_name, params

    # -- avaliacao final, sobre o holdout ----------------------------------
    def evaluate_holdout(
        self,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        mask: np.ndarray | None = None,
        h: np.ndarray | None = None,
    ) -> dict:
        """Retreina no treino completo com a melhor configuracao e mede no
        holdout. So esta funcao toca o conjunto de teste, e ela roda uma unica
        vez por experimento, DEPOIS da busca terminar."""
        if mask is None or h is None:
            if self.best_solution is None:
                raise RuntimeError("nenhuma solucao avaliada")
            mask, h = self.best_solution

        mask = np.asarray(mask).astype(bool)
        pipeline, model_name, params = self.fit_final(mask, h)
        X_tr = apply_mask(self.X_train, mask)
        X_te = apply_mask(X_test, mask)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred = pipeline.predict(X_te)

        metrics = {
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        }
        for name in ["f1_macro", "precision_macro", "recall_macro", "roc_auc"]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    metrics[name] = float(
                        get_scorer(name)(pipeline, X_te, y_test)
                    )
            except Exception:  # noqa: BLE001 - roc_auc falha em multiclasse
                metrics[name] = None

        return {
            "metrics": metrics,
            "selected_model": model_name,
            "best_params": params,
            "selected_features": X_tr.columns.tolist(),
            "n_features_selected": int(mask.sum()),
            "n_features_total": self.n_features,
            "cv_fitness": float(self.best_fitness),
        }


def safe_run(optimizer_fn, *args, **kwargs):
    """Executa um otimizador tolerando o fim do orcamento no meio de uma
    geracao. Sem isso, cada otimizador precisaria de try/except proprio."""
    try:
        return optimizer_fn(*args, **kwargs)
    except BudgetExhausted:
        return None
