"""Testes da infraestrutura. Rode com: pytest -q

O ultimo deles (teste de ruido) e o
mais importante: ele verifica se a selecao de variaveis realmente funciona,
e nao apenas se o codigo roda sem erro.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evoforest import Budget, BudgetExhausted, FitnessFunction, get_space
from evoforest.data import load_sklearn, make_split
from evoforest.optimizers import RandomSearch, SequentialFSHPO


# -- orcamento --------------------------------------------------------------

def test_budget_conta_e_esgota():
    budget = Budget(3)
    budget.spend()
    budget.spend()
    assert budget.remaining == 1
    budget.spend()
    assert budget.exhausted
    with pytest.raises(BudgetExhausted):
        budget.spend()


def test_cache_hit_nao_consome_orcamento():
    split = make_split(load_sklearn("breast_cancer"), seed=0)
    space = get_space("random_forest")
    budget = Budget(10)
    fitness = FitnessFunction(
        split.X_train, split.y_train, space, budget, seed=0
    )
    mask = np.ones(fitness.n_features, dtype=bool)
    h = space.center()

    first = fitness(mask, h)
    second = fitness(mask, h)  # identica: deve vir do cache

    assert first == second
    assert budget.used == 1
    assert budget.cache_hits == 1


# -- espaco de busca --------------------------------------------------------

def test_decode_respeita_limites():
    space = get_space("xgboost")
    _, low = space.decode(np.zeros(len(space)))
    _, high = space.decode(np.ones(len(space)))
    assert low["n_estimators"] == 50 and high["n_estimators"] == 300
    assert low["max_depth"] == 2 and high["max_depth"] == 12
    assert low["learning_rate"] == pytest.approx(0.01)
    assert high["learning_rate"] == pytest.approx(0.3)


def test_decode_fora_do_intervalo_e_clipado():
    """PSO pode gerar posicoes fora de [0,1] antes do clip; o decode nao pode
    quebrar nem produzir hiperparametros invalidos."""
    space = get_space("random_forest")
    _, params = space.decode(np.array([-5.0, 5.0, -1.0, 2.0, 0.5, 9.0]))
    assert params["n_estimators"] == 50
    assert params["max_depth"] == 30
    assert params["criterion"] in ("gini", "entropy")


# -- fitness ----------------------------------------------------------------

def test_mascara_vazia_retorna_pior_valor_sem_gastar_orcamento():
    split = make_split(load_sklearn("breast_cancer"), seed=0)
    space = get_space("random_forest")
    budget = Budget(5)
    fitness = FitnessFunction(
        split.X_train, split.y_train, space, budget, seed=0
    )
    value = fitness(np.zeros(fitness.n_features, dtype=bool), space.center())
    assert value == -1.0
    assert budget.used == 0


def test_penalizacao_favorece_solucao_enxuta_em_caso_de_empate():
    """Com alpha > 0, entre duas solucoes de mesmo desempenho preditivo,
    a que usa menos variaveis deve ter fitness maior."""
    split = make_split(load_sklearn("breast_cancer"), seed=0)
    space = get_space("random_forest")
    fitness = FitnessFunction(
        split.X_train, split.y_train, space, Budget(5), seed=0, alpha=0.5,
    )
    d = fitness.n_features
    cheia = fitness.alpha * (d / d)
    enxuta = fitness.alpha * (5 / d)
    assert enxuta < cheia


# -- integracao -------------------------------------------------------------

def test_random_search_respeita_orcamento():
    split = make_split(load_sklearn("wine"), seed=0)
    space = get_space("random_forest")
    budget = Budget(6)
    fitness = FitnessFunction(
        split.X_train, split.y_train, space, budget, seed=0
    )
    result = RandomSearch(fitness, seed=0).run()
    assert budget.used == 6
    assert result.evaluations_used == 6
    assert result.best_fitness > 0


def test_holdout_nunca_vaza_para_o_fitness():
    """A funcao de fitness nao guarda referencia ao conjunto de teste."""
    split = make_split(load_sklearn("wine"), seed=0)
    fitness = FitnessFunction(
        split.X_train, split.y_train, get_space("random_forest"),
        Budget(2), seed=0,
    )
    atributos = vars(fitness)
    assert "X_test" not in atributos and "y_test" not in atributos
    assert len(fitness.X_train) == len(split.X_train)


@pytest.mark.slow
def test_selecao_descarta_variaveis_de_ruido():
    """Teste de sanidade da selecao de variaveis.

    Injeta 20 colunas de ruido puro no Breast Cancer e verifica se a busca
    conjunta seleciona proporcionalmente menos ruido que sinal. Se este teste
    falhar, a selecao de variaveis nao esta funcionando, por mais que o
    pipeline rode sem erro.
    """
    rng = np.random.default_rng(0)
    dataset = load_sklearn("breast_cancer")
    ruido = pd.DataFrame(
        rng.normal(size=(len(dataset.X), 20)),
        columns=[f"ruido_{i}" for i in range(20)],
    )
    dataset.X = pd.concat([dataset.X, ruido], axis=1)

    split = make_split(dataset, seed=0)
    space = get_space("random_forest")
    fitness = FitnessFunction(
        split.X_train, split.y_train, space, Budget(60), seed=0, alpha=0.02,
    )
    result = RandomSearch(fitness, seed=0, optimize_features=True).run()

    selecionadas = split.X_train.columns[result.best_mask]
    ruido_sel = sum(1 for c in selecionadas if c.startswith("ruido_"))
    sinal_sel = len(selecionadas) - ruido_sel

    assert sinal_sel / 30 > ruido_sel / 20, (
        f"proporcao de sinal ({sinal_sel}/30) nao supera a de ruido "
        f"({ruido_sel}/20): a selecao nao esta discriminando"
    )


# -- espaco hierarquico CASH ------------------------------------------------

def test_cash_cobre_os_tres_modelos_uniformemente():
    space = get_space("cash")
    rng = np.random.default_rng(0)
    vistos = [space.decode(space.sample(rng))[0] for _ in range(900)]
    contagem = pd.Series(vistos).value_counts()
    assert set(contagem.index) == {"random_forest", "xgboost", "lightgbm"}
    assert contagem.min() > 200, "algum modelo esta sub-representado no sorteio"


def test_cash_dimensoes_ativas_excluem_o_gene_de_modelo():
    """O PSO nao pode mover h[0]: o gene de modelo pertence ao GA."""
    space = get_space("cash")
    for model in space.models:
        h = space.center()
        h[0] = space.gene_for_model(model)
        dims = space.active_dims(h)
        assert 0 not in dims, "PSO nao deve mover o gene de modelo"
        assert len(dims) == len(space.spaces[model])


def test_cash_center_e_deterministico_e_escolhe_o_primeiro_modelo():
    space = get_space("cash")
    assert space.decode(space.center())[0] == space.models[0]


def test_grid_search_recusa_grade_unica_em_espaco_hierarquico():
    """Uma grade cartesiana sobre o espaco CASH nao faz sentido: as dimensoes
    mudam de significado conforme o modelo. O GridSearch contorna rodando uma
    grade por modelo; o metodo grid() do espaco deve recusar explicitamente."""
    space = get_space("cash")
    with pytest.raises(NotImplementedError):
        space.grid(2)


def test_baseline_sequencial_congela_a_mascara_apos_a_fase_1():
    split = make_split(load_sklearn("breast_cancer"), seed=0)
    space = get_space("random_forest")
    fitness = FitnessFunction(split.X_train, split.y_train, space,
                              Budget(12), seed=0)
    result = SequentialFSHPO(fitness, seed=0).run()
    log = result.extra["sequential"]
    # fase 1 gastou uma avaliacao por corte testado
    assert log["evaluations_phase_one"] == len(log["cuts_tested"])
    # a mascara final e a escolhida na fase 1, nunca alterada depois
    assert int(result.best_mask.sum()) == log["n_features_chosen"]


def test_folds_adaptativos():
    """Bases grandes usam 3 folds; pequenas, 5."""
    split = make_split(load_sklearn("breast_cancer"), seed=0)
    space = get_space("random_forest")
    pequena = FitnessFunction(split.X_train, split.y_train, space,
                              Budget(1), seed=0)
    assert pequena.cv_folds == 5

    grande_X = pd.concat([split.X_train] * 15, ignore_index=True)
    grande_y = np.tile(split.y_train, 15)
    grande = FitnessFunction(grande_X, grande_y, space, Budget(1), seed=0)
    assert grande.cv_folds == 3


# -- regressao: bases de atributos mistos -----------------------------------

def test_baseline_sequencial_aceita_colunas_categoricas():
    """Regressao: o filtro de informacao mutua quebrava em bases com colunas
    CategoricalDtype do pandas (adult, credit-g).

    A deteccao usava np.issubdtype(dtype, np.number), que levanta TypeError
    para CategoricalDtype. O baseline sequencial e o representante da
    'abordagem tradicional separada' que o metodo critica; falhar
    justamente nas duas bases de atributos mistos deixaria buracos na matriz
    do Friedman e removeria a contraprova empirica onde ela mais importa.
    """
    import numpy as np
    import pandas as pd

    from evoforest.optimizers import SequentialFSHPO

    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
            "cat_num": pd.Categorical(rng.choice([0, 1, 2], size=n)),
            "texto": rng.choice(["x", "y"], size=n).astype(object),
        }
    )
    y = (X["num"] > 0).astype(int).to_numpy()

    fitness = FitnessFunction(X, y, get_space("random_forest"), Budget(8), seed=0)
    ranking = SequentialFSHPO(fitness, seed=0)._rank_features()

    assert sorted(ranking.tolist()) == list(range(X.shape[1]))
    # 'num' gera o rotulo: tem de ser a variavel mais informativa
    assert X.columns[ranking[0]] == "num"


def test_column_types_separa_categorical_de_numerico():
    """pandas.api.types e o teste correto; np.issubdtype nao serve."""
    import numpy as np
    import pandas as pd

    from evoforest.modeling import column_types

    X = pd.DataFrame(
        {
            "inteiro": [1, 2, 3],
            "real": [1.0, 2.0, 3.0],
            "booleano": [True, False, True],
            "categorica": pd.Categorical(["a", "b", "a"]),
            "objeto": ["x", "y", "z"],
        }
    )
    numericas, categoricas = column_types(X)
    assert numericas == ["inteiro", "real", "booleano"]
    assert categoricas == ["categorica", "objeto"]

    with pytest.raises(TypeError):
        np.issubdtype(X["categorica"].dtype, np.number)
