"""Espacos de busca: hiperparametros e selecao de algoritmo.

Duas decisoes de modelagem que atravessam o projeto inteiro.

1. NORMALIZACAO PARA O HIPERCUBO UNITARIO
   Todo hiperparametro e representado internamente como um real em [0, 1].
   decode() traduz esse vetor para os valores reais do modelo. Assim o PSO
   move particulas em [0,1]^k sem precisar saber que max_depth e inteiro
   entre 2 e 30 e que learning_rate e log-uniforme entre 0.01 e 0.3.

2. ESPACO HIERARQUICO (CASH)
   O CASH exige que a escolha do ALGORITMO tambem seja otimizada, nao
   fixada pelo usuario. A codificacao adotada e a padrao para espacos
   condicionais:

       h = [ g_modelo | p_1  p_2  ...  p_K ]
             ^gene      ^parametros, K = max_k entre os modelos

   O gene g_modelo seleciona RF, XGBoost ou LightGBM. Cada modelo consome
   as primeiras k dimensoes de parametros; as demais ficam INATIVAS (existem
   no vetor, mas nao influenciam o modelo treinado). Dimensoes inativas sao
   comuns em CASH e nao prejudicam a busca, apenas adicionam neutralidade
   genetica ao espaco.

   Consequencia pratica: o mesmo vetor
   pode decodificar para modelos diferentes conforme g_modelo, entao a
   semantica das dimensoes de parametro e CONDICIONAL ao gene de modelo.
   E por isso que o gene de modelo e evoluido pelo GA (discreto, muda por
   mutacao pontual) e nao pelo PSO (continuo, atravessaria modelos no meio
   de uma trajetoria e tornaria a velocidade sem sentido).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MODEL_NAMES: tuple[str, ...] = ("random_forest", "xgboost", "lightgbm")


@dataclass
class Param:
    """Um hiperparametro. kind: 'int', 'float', 'cat'."""

    name: str
    kind: str
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple | None = None

    def decode(self, u: float) -> object:
        u = float(np.clip(u, 0.0, 1.0))
        if self.kind == "cat":
            idx = min(int(u * len(self.choices)), len(self.choices) - 1)
            return self.choices[idx]
        if self.log:
            value = math.exp(
                math.log(self.low) + u * (math.log(self.high) - math.log(self.low))
            )
        else:
            value = self.low + u * (self.high - self.low)
        if self.kind == "int":
            return int(round(value))
        return float(value)


class SearchSpace:
    """Espaco de um unico modelo. decode() devolve (nome_do_modelo, params)
    para ter a mesma assinatura do CASHSpace: assim o restante do sistema
    nao precisa saber com qual dos dois esta lidando."""

    is_hierarchical = False

    def __init__(self, model_name: str, params: list[Param]):
        self.model_name = model_name
        self.params = params

    def __len__(self) -> int:
        return len(self.params)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    def decode(self, u: np.ndarray) -> tuple[str, dict]:
        params = {p.name: p.decode(u[i]) for i, p in enumerate(self.params)}
        return self.model_name, params

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(len(self))

    def center(self) -> np.ndarray:
        return np.full(len(self), 0.5)

    def active_dims(self, u: np.ndarray) -> np.ndarray:
        """Indices que o PSO deve movimentar. Aqui, todos."""
        return np.arange(len(self))

    def grid(self, points_per_dim: int) -> np.ndarray:
        axes = [np.linspace(0.0, 1.0, points_per_dim) for _ in self.params]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)

    def describe(self) -> str:
        return f"{self.model_name} ({len(self)} hiperparametros)"


class CASHSpace:
    """Espaco hierarquico: gene de modelo + parametros condicionais.

    Layout do vetor h, com K = max(k_i) entre os modelos:
        h[0]      gene de modelo, em [0,1] -> indice em MODEL_NAMES
        h[1:1+K]  parametros; o modelo escolhido usa as primeiras k_i
    """

    is_hierarchical = True

    def __init__(self, spaces: dict[str, SearchSpace] | None = None,
                 models: tuple[str, ...] = MODEL_NAMES):
        self.spaces = spaces if spaces is not None else SPACES
        self.models = tuple(models)
        self.max_params = max(len(self.spaces[m]) for m in self.models)

    def __len__(self) -> int:
        return 1 + self.max_params

    @property
    def names(self) -> list[str]:
        return ["__model__"] + [f"p{i}" for i in range(self.max_params)]

    # -- gene de modelo ----------------------------------------------------
    def model_index(self, gene: float) -> int:
        gene = float(np.clip(gene, 0.0, 1.0))
        return min(int(gene * len(self.models)), len(self.models) - 1)

    def model_of(self, u: np.ndarray) -> str:
        return self.models[self.model_index(u[0])]

    def gene_for_model(self, model_name: str) -> float:
        """Valor de gene que decodifica para o modelo dado. Usado para
        inicializar solucoes e para o baseline sequencial."""
        idx = self.models.index(model_name)
        # centro da faixa daquele modelo, para nao ficar na fronteira
        return (idx + 0.5) / len(self.models)

    # -- interface comum ---------------------------------------------------
    def decode(self, u: np.ndarray) -> tuple[str, dict]:
        model_name = self.model_of(u)
        sub = self.spaces[model_name]
        k = len(sub)
        _, params = sub.decode(u[1 : 1 + k])
        return model_name, params

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(len(self))

    def center(self) -> np.ndarray:
        """Ponto de partida: primeiro modelo da lista, parametros no meio.
        Nao use 0.5 no gene: isso escolheria arbitrariamente o modelo do meio
        e mudaria o baseline 'default' sem que ninguem percebesse."""
        u = np.full(len(self), 0.5)
        u[0] = self.gene_for_model(self.models[0])
        return u

    def active_dims(self, u: np.ndarray) -> np.ndarray:
        """Dimensoes que o PSO deve movimentar, dado o modelo atual.

        Retorna apenas os parametros ATIVOS do modelo escolhido. O gene de
        modelo (indice 0) fica de fora de proposito: quem o altera e o GA.
        Movimentar dimensoes inativas gastaria orcamento em mudancas que nao
        alteram o modelo treinado (o cache ate absorveria, mas o enxame
        perderia diversidade util)."""
        model_name = self.model_of(u)
        k = len(self.spaces[model_name])
        return np.arange(1, 1 + k)

    def grid(self, points_per_dim: int) -> np.ndarray:
        raise NotImplementedError(
            "Grid Search nao se aplica diretamente a um espaco hierarquico. "
            "Use GridSearch, que roda uma grade por modelo e divide o "
            "orcamento igualmente entre eles: e exatamente o fluxo manual que "
            "o baseline deve representar."
        )

    def describe(self) -> str:
        detail = ", ".join(f"{m}:{len(self.spaces[m])}" for m in self.models)
        return f"CASH ({len(self.models)} modelos, dim={len(self)}) [{detail}]"


# --------------------------------------------------------------------------
# Definicoes por modelo. Limites baseados em Bischl et al. (2023) e na
# documentacao de cada biblioteca. O teto de n_estimators e 300, nao 500:
# reduz quase pela metade o custo por avaliacao sem alterar conclusoes.
# --------------------------------------------------------------------------

SPACES: dict[str, SearchSpace] = {
    "random_forest": SearchSpace(
        "random_forest",
        [
            Param("n_estimators", "int", 50, 300),
            Param("max_depth", "int", 2, 30),
            Param("min_samples_split", "int", 2, 40),
            Param("min_samples_leaf", "int", 1, 20),
            Param("max_features", "float", 0.1, 1.0),
            Param("criterion", "cat", choices=("gini", "entropy")),
        ],
    ),
    "xgboost": SearchSpace(
        "xgboost",
        [
            Param("n_estimators", "int", 50, 300),
            Param("max_depth", "int", 2, 12),
            Param("learning_rate", "float", 0.01, 0.3, log=True),
            Param("subsample", "float", 0.5, 1.0),
            Param("colsample_bytree", "float", 0.5, 1.0),
            Param("reg_lambda", "float", 1e-3, 10.0, log=True),
            Param("min_child_weight", "float", 1e-2, 20.0, log=True),
        ],
    ),
    "lightgbm": SearchSpace(
        "lightgbm",
        [
            Param("n_estimators", "int", 50, 300),
            Param("num_leaves", "int", 8, 256),
            Param("learning_rate", "float", 0.01, 0.3, log=True),
            Param("subsample", "float", 0.5, 1.0),
            Param("colsample_bytree", "float", 0.5, 1.0),
            Param("reg_lambda", "float", 1e-3, 10.0, log=True),
            Param("min_child_samples", "int", 5, 100),
        ],
    ),
}


def get_space(model_name: str) -> SearchSpace | CASHSpace:
    """'cash' devolve o espaco hierarquico; um nome de modelo devolve o
    espaco daquele modelo (modo de comparacao controlada)."""
    if model_name == "cash":
        return CASHSpace(SPACES)
    if model_name not in SPACES:
        raise KeyError(
            f"modelo desconhecido: {model_name}. Use {list(SPACES)} ou 'cash'"
        )
    return SPACES[model_name]
