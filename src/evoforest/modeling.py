"""Pipeline de pre-processamento + estimador.

Uma decisao a registrar: a normalizacao de atributos numericos NAO altera o
comportamento de modelos baseados em arvores,
que sao invariantes a transformacoes monotonicas de escala. Ela e mantida no
pipeline por consistencia e para viabilizar extensao futura a modelos
sensiveis a escala, com custo de processamento irrelevante. Listar a
normalizacao como funcionalidade sem essa ressalva seria enganoso.

Determinismo: o numero de threads e controlado por EVOFOREST_N_JOBS (default
1). Com 1 thread os tres estimadores sao bit-a-bit reprodutiveis dada a
semente. Valores maiores aceleram, mas LightGBM e XGBoost podem introduzir
nao-determinismo de ponto flutuante na construcao paralela de histogramas.
Como o criterio de prioridade do projeto e correcao > reprodutibilidade >
desempenho, o default e 1.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

N_JOBS = int(os.environ.get("EVOFOREST_N_JOBS", "1"))


def apply_mask(X: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Devolve X apenas com as colunas ativas, preservando nomes e ordem.

    Os nomes das colunas sao usados no relatorio final (selected_features),
    entao a mascara precisa ser aplicada por posicao sobre X.columns e nao
    por reindexacao.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] != X.shape[1]:
        raise ValueError(
            f"mascara de tamanho {mask.shape[0]} para {X.shape[1]} colunas"
        )
    return X.loc[:, X.columns[mask]]


def column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Separa colunas numericas de categoricas.

    Usa pandas.api.types e NAO np.issubdtype(dtype, np.number): numpy nao
    interpreta CategoricalDtype e levanta TypeError em bases de atributos
    mistos como adult e credit-g. Ponto unico de verdade sobre tipos de
    coluna no projeto; qualquer componente que precise dessa distincao deve
    chamar esta funcao.
    """
    numeric, categorical = [], []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric, categorical = column_types(X)
    blocks = []
    if numeric:
        blocks.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        blocks.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(blocks, remainder="drop")


def build_estimator(model_name: str, params: dict, seed: int):
    """Instancia o estimador com os hiperparametros ja decodificados."""
    params = dict(params)

    if model_name == "random_forest":
        return RandomForestClassifier(
            random_state=seed, n_jobs=N_JOBS, **params
        )

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            random_state=seed,
            n_jobs=N_JOBS,
            tree_method="hist",
            verbosity=0,
            eval_metric="logloss",
            **params,
        )

    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            random_state=seed,
            n_jobs=N_JOBS,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            **params,
        )

    raise KeyError(f"modelo desconhecido: {model_name}")


def build_pipeline(X: pd.DataFrame, model_name: str, params: dict, seed: int) -> Pipeline:
    """Pipeline completo: pre-processamento ajustado dentro de cada fold.

    O pre-processador faz parte do Pipeline de proposito. Ajusta-lo fora da
    validacao cruzada vazaria estatisticas dos folds de validacao para o
    treino, uma forma sutil de leakage.
    """
    return Pipeline(
        [
            ("prep", build_preprocessor(X)),
            ("model", build_estimator(model_name, params, seed)),
        ]
    )
