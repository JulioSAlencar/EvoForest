"""EvoForest / evoforest.

Otimizacao conjunta de selecao de algoritmo, selecao de variaveis e
hiperparametros, formulada como instancia do CASH restrita a modelos baseados
em arvores e resolvida por um esquema alternado GA + PSO sob orcamento fixo de
avaliacoes.
"""

from .budget import Budget, BudgetExhausted
from .fitness import FitnessFunction, safe_run
from .search_spaces import (
    MODEL_NAMES,
    SPACES,
    CASHSpace,
    Param,
    SearchSpace,
    get_space,
)

__all__ = [
    "Budget",
    "BudgetExhausted",
    "FitnessFunction",
    "safe_run",
    "get_space",
    "SearchSpace",
    "CASHSpace",
    "Param",
    "SPACES",
    "MODEL_NAMES",
]
