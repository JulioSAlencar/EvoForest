"""Contabilidade de avaliacoes da funcao objetivo.

O orcamento e a MOEDA COMUM que torna a comparacao justa. Grid Search nao tem
geracoes, o GA tem, o PSO tem iteracoes: nenhuma dessas unidades e comparavel.
O que e comparavel e quantas vezes cada metodo efetivamente TREINOU um modelo.

Definicao adotada: uma avaliacao
e uma chamada da funcao de aptidao que resulta em treinamento efetivo, ainda
que envolva multiplas particoes da validacao cruzada interna. O criterio e
identico para todos os metodos comparados.

Duas situacoes NAO consomem orcamento, porque nao ha treinamento novo:
  - cache hit: a configuracao ja foi avaliada antes;
  - mascara vazia: solucao invalida, rejeitada antes de chegar ao estimador.

Cache hits sao contabilizados separadamente e reportados: a taxa de
aproveitamento e um dado do experimento, nao um detalhe de implementacao.
"""

from __future__ import annotations


class BudgetExhausted(Exception):
    """Levantada quando nao ha saldo para mais uma avaliacao.

    O otimizador NAO deve capturar isso: Optimizer.run() ja trata, encerrando
    a busca de onde estiver, inclusive no meio de uma geracao do GA ou de uma
    iteracao do PSO. E isso que garante que nenhum metodo ultrapasse o
    orcamento nominal por rodar "so mais uma geracao".
    """


class Budget:
    """Contador de avaliacoes com teto rigido."""

    def __init__(self, max_evaluations: int):
        if max_evaluations < 1:
            raise ValueError("max_evaluations deve ser >= 1")
        self.max_evaluations = int(max_evaluations)
        self.used = 0
        self.cache_hits = 0

    @property
    def remaining(self) -> int:
        return self.max_evaluations - self.used

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    @property
    def cache_hit_rate(self) -> float:
        """Fracao das consultas a funcao de aptidao atendidas pelo cache."""
        total = self.used + self.cache_hits
        return (self.cache_hits / total) if total else 0.0

    def spend(self, n: int = 1) -> None:
        if n > self.remaining:
            raise BudgetExhausted(
                f"orcamento esgotado: {self.used}/{self.max_evaluations} "
                f"avaliacoes usadas, pedido de mais {n}"
            )
        self.used += n

    def register_cache_hit(self) -> None:
        self.cache_hits += 1

    def to_dict(self) -> dict:
        return {
            "max_evaluations": self.max_evaluations,
            "used": self.used,
            "remaining": self.remaining,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
        }

    def __repr__(self) -> str:
        return (
            f"Budget(used={self.used}/{self.max_evaluations}, "
            f"cache_hits={self.cache_hits})"
        )
