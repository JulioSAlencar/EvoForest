"""Interface comum a todos os otimizadores.

Toda a comparabilidade do experimento depende desta classe. Ela garante que:

  - todos os metodos recebem o MESMO orcamento e a MESMA funcao de aptidao;
  - todos param exatamente quando o orcamento acaba, sem "so mais uma
    geracao" (BudgetExhausted e capturado aqui, e so aqui);
  - todos devolvem o MELHOR PAR JA VISTO (elitismo global), nunca a ultima
    solucao produzida. Sem isso, um metodo estocastico poderia ser penalizado
    por terminar num ponto ruim que ele mesmo ja havia superado.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..budget import BudgetExhausted


@dataclass
class Result:
    best_fitness: float
    best_mask: np.ndarray
    best_h: np.ndarray
    evaluations_used: int
    cache_hits: int = 0
    extra: dict = field(default_factory=dict)


class Optimizer:
    name = "optimizer"

    def __init__(self, fitness, seed: int):
        self.fitness = fitness
        self.seed = int(seed)
        # Toda aleatoriedade do otimizador sai daqui. Nao use np.random global:
        # isso quebraria a reprodutibilidade prometida por --seed.
        self.rng = np.random.default_rng(seed)

    # -- ciclo de vida ------------------------------------------------------
    def run(self) -> Result:
        try:
            self._search()
        except BudgetExhausted:
            # Fim de orcamento no meio de uma geracao/iteracao e o caso NORMAL,
            # nao um erro: e assim que o teto de avaliacoes e respeitado.
            pass
        return self._result()

    def _search(self) -> None:
        raise NotImplementedError("subclasse deve implementar _search")

    def _result(self) -> Result:
        if self.fitness.best_solution is None:
            raise RuntimeError(
                f"{self.name}: nenhuma solucao foi avaliada; orcamento "
                f"insuficiente ou busca vazia"
            )
        mask, h = self.fitness.best_solution
        return Result(
            best_fitness=float(self.fitness.best_fitness),
            best_mask=np.asarray(mask, dtype=bool).copy(),
            best_h=np.asarray(h, dtype=float).copy(),
            evaluations_used=self.fitness.budget.used,
            cache_hits=self.fitness.budget.cache_hits,
            extra={},
        )

    # -- utilitarios de mascara --------------------------------------------
    def all_features(self) -> np.ndarray:
        return np.ones(self.fitness.n_features, dtype=bool)

    def random_mask(self, p_active: float = 0.5) -> np.ndarray:
        """Mascara aleatoria com ao menos uma variavel ativa.

        A garantia de nao-vacuidade e feita aqui, na geracao, e nao por
        rejeicao posterior. Uma mascara vazia nao consome orcamento (a funcao
        de aptidao a rejeita antes de treinar), entao rejeitar depois nao
        custaria avaliacoes, mas distorceria silenciosamente a distribuicao de
        mascaras em bases de baixa dimensionalidade: com d = 5, uma mascara em
        cada 32 sairia vazia.
        """
        mask = self.rng.random(self.fitness.n_features) < p_active
        if not mask.any():
            mask[self.rng.integers(self.fitness.n_features)] = True
        return mask
