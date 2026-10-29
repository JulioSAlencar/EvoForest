"""Baselines. Cada um ocupa uma posicao na tabela de ablacao:

    metodo                    conjunto?   adaptativo?
    -----------------------   ---------   -----------
    default                   nao         nao
    grid_search               nao         nao
    random_search             nao         nao
    sequential_fs_hpo         nao         parcial
    random_search_joint       SIM         nao
    ga_pso (hybrid.py)        SIM         SIM

Comparar random_search_joint com random_search isola o efeito de ser
conjunto. Comparar ga_pso com random_search_joint isola o efeito de ser
adaptativo. Sem esses dois pontos de apoio, um eventual ganho do ga_pso nao
pode ser atribuido a nenhum dos dois fatores e a pergunta de pesquisa fica
sem resposta.
"""

from __future__ import annotations

import numpy as np

from .base import Optimizer


class DefaultBaseline(Optimizer):
    """Hiperparametros default, todas as variaveis. Custa 1 avaliacao e da o
    piso: se uma metaheuristica com 300 avaliacoes nao superar isso, ha bug."""

    name = "default"

    def _search(self) -> None:
        self.fitness(self.all_features(), self.fitness.space.center())


class RandomSearch(Optimizer):
    name = "random_search"

    def __init__(self, fitness, seed, optimize_features: bool = False,
                 p_active: float = 0.5):
        super().__init__(fitness, seed)
        self.optimize_features = optimize_features
        self.p_active = p_active
        if optimize_features:
            self.name = "random_search_joint"

    def _search(self) -> None:
        self.fitness(self.all_features(), self.fitness.space.center())
        while not self.fitness.budget.exhausted:
            mask = (
                self.random_mask(self.p_active)
                if self.optimize_features
                else self.all_features()
            )
            self.fitness(mask, self.fitness.space.sample(self.rng))


class GridSearch(Optimizer):
    """Grade cartesiana sobre hiperparametros, todas as variaveis ativas.

    Em espaco hierarquico (CASH) uma grade unica nao faz sentido: as
    dimensoes mudam de significado conforme o modelo. A adaptacao adotada e
    o que um praticante faz na mao, uma grade por modelo com o orcamento
    dividido igualmente, ficando com o melhor resultado. E o baseline honesto
    para o fluxo manual que o trabalho quer superar.
    """

    name = "grid_search"

    def __init__(self, fitness, seed, points_per_dim: int | None = None):
        super().__init__(fitness, seed)
        self.points_per_dim = points_per_dim
        self.grid_info: list[dict] = []

    def _points_for(self, k: int, budget: int) -> int:
        """Maior granularidade que cabe no orcamento. Com k=7 e 300
        avaliacoes, 2 pontos por dimensao ja dao 128 combinacoes e 3 dariam
        2187: a explosao combinatoria que motiva o trabalho. Reporte esse
        numero de referencia: e o piso contra o qual qualquer busca e comparada."""
        if self.points_per_dim:
            return self.points_per_dim
        points = 2
        while (points + 1) ** k <= budget:
            points += 1
        return points

    def _run_grid(self, sub_space, budget_share: int, gene: float | None) -> None:
        k = len(sub_space)
        points = self._points_for(k, budget_share)
        grid = sub_space.grid(points)
        # Embaralha: se o orcamento acabar no meio, a porcao explorada nao
        # sera um canto sistematico do espaco.
        order = self.rng.permutation(len(grid))[:budget_share]
        mask = self.all_features()
        dim = len(self.fitness.space)
        for idx in order:
            if gene is None:
                h = grid[idx]
            else:  # espaco hierarquico: monta o vetor completo
                h = np.full(dim, 0.5)
                h[0] = gene
                h[1 : 1 + k] = grid[idx]
            self.fitness(mask, h)
        self.grid_info.append(
            {
                "model": sub_space.model_name,
                "points_per_dim": points,
                "grid_size": int(points**k),
                "budget_share": budget_share,
            }
        )

    def _search(self) -> None:
        space = self.fitness.space
        if not getattr(space, "is_hierarchical", False):
            self._run_grid(space, self.fitness.budget.max_evaluations, gene=None)
            return

        share = self.fitness.budget.max_evaluations // len(space.models)
        for model_name in space.models:
            self._run_grid(
                space.spaces[model_name], share, space.gene_for_model(model_name)
            )

    def _result(self):
        result = super()._result()
        result.extra["grids"] = self.grid_info
        return result


class SequentialFSHPO(Optimizer):
    """Baseline sequencial: seleciona variaveis PRIMEIRO, depois otimiza
    hiperparametros com a mascara congelada.

    Este e o representante literal da "abordagem tradicional separada" que a
    o metodo critica. Sem ele, a critica fica sem contraprova empirica.

    Protocolo (fracao do orcamento configuravel, default 30/70):

      Fase 1  ranqueia variaveis por informacao mutua (filtro, calculado uma
              unica vez, sem custo de avaliacao) e testa alguns cortes
              (top 25%, 50%, 75%, 100%) com hiperparametros default.
              Fica com o melhor corte.
      Fase 2  Random Search sobre hiperparametros, mascara congelada.

    O filtro e calculado apenas sobre o TREINO e nunca ve o holdout. Se
    quiser trocar o criterio de filtro, o ponto de troca esta isolado em
    _rank_features.
    """

    name = "sequential_fs_hpo"

    def __init__(self, fitness, seed, cuts: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)):
        super().__init__(fitness, seed)
        self.cuts = cuts
        self.phase_log: dict = {}

    def _rank_features(self) -> np.ndarray:
        """Indices das variaveis, da mais para a menos informativa.

        A deteccao de colunas categoricas usa modeling.column_types, e nao
        np.issubdtype(dtype, np.number): numpy nao interpreta o CategoricalDtype
        do pandas e levanta TypeError. Sem isso este baseline falha exatamente
        nas bases de atributos mistos (adult, credit-g) e some da tabela de
        ablacao justamente onde a comparacao interessa.
        """
        from sklearn.feature_selection import mutual_info_classif
        from sklearn.preprocessing import OrdinalEncoder

        from ..modeling import column_types

        X = self.fitness.X_train.copy()
        _, categoricas = column_types(X)
        for col in categoricas:
            X[col] = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ).fit_transform(X[[col]].astype(str))
        X = X.apply(lambda c: c.fillna(c.median()))
        scores = mutual_info_classif(
            X.to_numpy(dtype=float), self.fitness.y_train, random_state=self.seed
        )
        return np.argsort(scores)[::-1]

    def _phase_one(self) -> np.ndarray:
        ranking = self._rank_features()
        d = self.fitness.n_features
        center = self.fitness.space.center()

        best_mask, best_value = None, -np.inf
        for cut in self.cuts:
            k = max(1, int(round(cut * d)))
            mask = np.zeros(d, dtype=bool)
            mask[ranking[:k]] = True
            value = self.fitness(mask, center)
            if value > best_value:
                best_mask, best_value = mask, value

        self.phase_log = {
            "cuts_tested": list(self.cuts),
            "n_features_chosen": int(best_mask.sum()),
            "fitness_after_fs": float(best_value),
            "evaluations_phase_one": self.fitness.budget.used,
        }
        return best_mask

    def _search(self) -> None:
        mask = self._phase_one()
        while not self.fitness.budget.exhausted:
            self.fitness(mask, self.fitness.space.sample(self.rng))

    def _result(self):
        result = super()._result()
        result.extra["sequential"] = self.phase_log
        return result
