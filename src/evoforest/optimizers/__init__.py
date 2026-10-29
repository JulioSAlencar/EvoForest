"""Registro de otimizadores.

REGISTRY e a unica fonte de verdade sobre quais metodos existem: a CLI de
run_experiment.py deriva suas escolhas dele, entao acrescentar um otimizador
aqui basta para torna-lo executavel.

'random_search_joint' NAO aparece no registro porque nao e uma classe
distinta: e o mesmo RandomSearch com optimize_features=True. Manter uma classe
so, ligada por uma flag, e o que garante que as duas linhas da tabela de
ablacao diferem em exatamente UM fator. run_batch.py faz a traducao do rotulo
para a flag.
"""

from .base import Optimizer, Result
from .baselines import DefaultBaseline, GridSearch, RandomSearch, SequentialFSHPO
from .hybrid import AlternatingGAPSO

REGISTRY = {
    "default": DefaultBaseline,
    "grid_search": GridSearch,
    "random_search": RandomSearch,
    "sequential_fs_hpo": SequentialFSHPO,
    "ga_pso": AlternatingGAPSO,
}

__all__ = [
    "Optimizer",
    "Result",
    "DefaultBaseline",
    "GridSearch",
    "RandomSearch",
    "SequentialFSHPO",
    "AlternatingGAPSO",
    "REGISTRY",
]
