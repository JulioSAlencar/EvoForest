"""Carregamento de ARFF local e repasse da parametrizacao do ga_pso.

Duas coisas que, se quebrarem em silencio, so aparecem depois de horas de CPU:
carregar a base errada e rodar o metodo com a configuracao errada.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from evoforest.data import find_local_arff, load_arff, make_split

ARFF_CREDITCARD = RAIZ / "datasets" / "credit-card-fraud" / "creditcard-1597.arff"


# -- parser ARFF (sinteticos, rapidos) --------------------------------------

def escreve_arff(destino: Path, linhas_dados: list[str], nominal="{'sim','nao'}") -> Path:
    destino.write_text(
        "@relation teste\n"
        "@attribute num numeric\n"
        "@attribute inteiro numeric\n"
        f"@attribute 'com espaco' {nominal}\n"
        "@attribute alvo {'0','1'}\n"
        "@data\n" + "\n".join(linhas_dados) + "\n"
    )
    return destino


def test_arff_le_atributos_tipos_e_alvo(tmp_path):
    caminho = escreve_arff(tmp_path / "t.arff", [
        "1.5,10,'sim','0'", "2.5,20,'nao','1'", "3.5,30,'sim','0'",
    ])
    d = load_arff(caminho, name="t", openml_id=123)

    assert list(d.X.columns) == ["num", "inteiro", "com espaco"]
    assert d.n_samples == 3 and d.n_features == 3
    assert d.openml_id == 123 and d.source == "arff_local"
    assert d.class_names == ["0", "1"]


def test_arff_nominal_vira_categorical_e_nao_numero():
    """modeling.column_types decide o pre-processamento pelo dtype: um nominal
    lido como inteiro seria escalado como numero."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        caminho = escreve_arff(Path(tmp) / "t.arff", [
            "1.0,1,'sim','0'", "2.0,2,'nao','1'",
        ], nominal="{'0','1'}")
        d = load_arff(caminho, name="t")

    from evoforest.modeling import column_types

    numericas, categoricas = column_types(d.X)
    assert categoricas == ["com espaco"], "nominal deveria ser Categorical"
    assert numericas == ["num", "inteiro"]


def test_arff_interrogacao_vira_nan(tmp_path):
    caminho = escreve_arff(tmp_path / "t.arff", [
        "1.0,1,'sim','0'", "?,2,'nao','1'",
    ])
    d = load_arff(caminho, name="t")
    assert d.X["num"].isna().sum() == 1


def test_arff_alvo_explicito_e_respeitado(tmp_path):
    caminho = escreve_arff(tmp_path / "t.arff", [
        "1.0,1,'sim','0'", "2.0,2,'nao','1'",
    ])
    d = load_arff(caminho, name="t", target="inteiro")
    assert "inteiro" not in d.X.columns and "alvo" in d.X.columns


def test_arff_alvo_inexistente_falha_alto(tmp_path):
    caminho = escreve_arff(tmp_path / "t.arff", ["1.0,1,'sim','0'"])
    with pytest.raises(KeyError, match="nao esta entre os atributos"):
        load_arff(caminho, name="t", target="inexistente")


def test_arff_truncado_falha_alto(tmp_path):
    """Um ARFF sem @data e o sintoma de download interrompido — o problema que
    motivou o arquivo local. Tem de falhar, nunca devolver base vazia."""
    caminho = tmp_path / "truncado.arff"
    caminho.write_text("@relation t\n@attribute a numeric\n")
    with pytest.raises(ValueError, match="sem secao @data"):
        load_arff(caminho, name="t")


def test_arff_sem_linhas_de_dados_falha_alto(tmp_path):
    caminho = tmp_path / "vazio.arff"
    caminho.write_text("@relation t\n@attribute a numeric\n@attribute b {'0','1'}\n@data\n")
    with pytest.raises(ValueError, match="nenhuma linha de dados"):
        load_arff(caminho, name="t")


def test_find_local_arff_prefere_o_id_pedido(tmp_path, monkeypatch):
    import evoforest.data as data

    monkeypatch.setattr(data, "LOCAL_DATASETS_DIR", tmp_path)
    pasta = tmp_path / "base"; pasta.mkdir()
    (pasta / "outra-999.arff").write_text("x")
    (pasta / "certa-1597.arff").write_text("x")

    assert data.find_local_arff("base", 1597).name == "certa-1597.arff"
    assert data.find_local_arff("inexistente", 1597) is None


# -- creditcard real ---------------------------------------------------------

@pytest.mark.skipif(not ARFF_CREDITCARD.exists(),
                    reason="ARFF local de credit-card-fraud nao disponivel")
@pytest.mark.slow
def test_creditcard_local_confere_com_o_declarado():
    """Valida o arquivo local contra o que config/datasets.yaml declara.

    Sem correcao silenciosa: qualquer divergencia falha e mostra
    esperado/obtido.
    """
    import yaml

    cfg = yaml.safe_load((RAIZ / "config" / "datasets.yaml").read_text())
    entrada = next(d for d in cfg["datasets"] if d["name"] == "credit-card-fraud")
    esperado = entrada["expected"]

    d = load_arff(ARFF_CREDITCARD, name="credit-card-fraud",
                  target=entrada["target"], openml_id=entrada["openml_id"])

    obtido = {
        "n_samples": d.n_samples,
        "n_features": d.n_features,
        "n_classes": d.n_classes,
        "minority_count": int(np.bincount(d.y).min()),
    }
    assert obtido == esperado, f"esperado={esperado} obtido={obtido}"
    assert d.openml_id == 1597
    assert entrada["target"] not in d.X.columns
    assert d.X.notna().all().all(), "o ARFF nao deveria ter faltantes"


@pytest.mark.skipif(not ARFF_CREDITCARD.exists(),
                    reason="ARFF local de credit-card-fraud nao disponivel")
@pytest.mark.slow
def test_creditcard_local_percorre_o_pipeline():
    """ARFF local -> loader -> subamostragem -> split -> pipeline -> fitness."""
    from evoforest import Budget, FitnessFunction, get_space
    from evoforest.data import subsample
    from evoforest.optimizers import DefaultBaseline

    d = load_arff(ARFF_CREDITCARD, name="credit-card-fraud",
                  target="Class", openml_id=1597)
    d = subsample(d, 3000, seed=0)
    assert d.n_samples == 3000
    assert d.y.sum() >= 1, "a subamostragem estratificada perdeu a classe rara"

    divisao = make_split(d, seed=0)
    fitness = FitnessFunction(divisao.X_train, divisao.y_train,
                              get_space("cash"), Budget(2), seed=0)
    resultado = DefaultBaseline(fitness, seed=0).run()
    assert np.isfinite(resultado.best_fitness)

    relatorio = fitness.evaluate_holdout(divisao.X_test, divisao.y_test,
                                         resultado.best_mask, resultado.best_h)
    assert 0.0 <= relatorio["metrics"]["balanced_accuracy"] <= 1.0


# -- parametrizacao do ga_pso chega ao otimizador ---------------------------

def test_benchmark_monta_comando_com_optimizer_params():
    """O lote precisa passar --optimizer-params para o ga_pso: sem isso o
    metodo roda com os defaults (nominal 526) e e truncado pelo orcamento."""
    from evoforest.cli import benchmark
    from evoforest.tuning import nominal_cost, recommend

    calibrada = recommend(300).as_dict()
    assert nominal_cost(calibrada) == 297
    assert calibrada == {
        "n_cycles": 4, "ga_population": 14, "ga_generations": 3,
        "pso_particles": 8, "pso_iterations": 4,
    }

    capturado = {}

    class ProcFalso:
        returncode = 0
        stdout = stderr = ""

    def fake_run(cmd, **kwargs):
        capturado["cmd"] = cmd
        return ProcFalso()

    original = benchmark.subprocess.run
    benchmark.subprocess.run = fake_run
    try:
        benchmark.run_one("breast_cancer", None, "cash", "ga_pso", 0, 300,
                          Path("/tmp/inexistente-para-teste"), None,
                          ga_pso_params=calibrada)
    finally:
        benchmark.subprocess.run = original

    cmd = capturado["cmd"]
    assert "--optimizer-params" in cmd
    enviados = json.loads(cmd[cmd.index("--optimizer-params") + 1])
    assert enviados == calibrada
    assert cmd[cmd.index("--budget") + 1] == "300"


def test_config_efetiva_do_ga_pso_vai_para_o_resultado():
    """O JSON tem de registrar o que o otimizador USOU, e nao o que veio da
    linha de comando: omitir a flag gravaria {} e apagaria o rastro."""
    from evoforest import Budget, FitnessFunction, get_space
    from evoforest.data import load_sklearn
    from evoforest.optimizers import AlternatingGAPSO

    divisao = make_split(load_sklearn("wine"), seed=0)
    fitness = FitnessFunction(divisao.X_train, divisao.y_train,
                              get_space("cash"), Budget(30), seed=0)
    params = {"n_cycles": 2, "ga_population": 5, "ga_generations": 2,
              "pso_particles": 4, "pso_iterations": 2}
    resultado = AlternatingGAPSO(fitness, seed=0, **params).run()

    config = resultado.extra["config"]
    for chave, valor in params.items():
        assert config[chave] == valor
    assert config["nominal_cost"] == 1 + 2 * (5 * 2 + 4 * 2) == 37
    assert config["budget"] == 30
    assert resultado.extra["cycles_completed"] == len(resultado.extra["cycles"])


def test_nominal_cost_bate_com_a_formula_da_calibracao():
    """A aritmetica de evoforest.tuning e a do otimizador nao podem divergir:
    e ela que decide, sem treinar nada, se a execucao cabe no orcamento."""
    from evoforest import Budget, FitnessFunction, get_space
    from evoforest.data import load_sklearn
    from evoforest.optimizers import AlternatingGAPSO
    from evoforest.tuning import nominal_cost, recommend

    calibrada = recommend(300).as_dict()
    divisao = make_split(load_sklearn("wine"), seed=0)
    fitness = FitnessFunction(divisao.X_train, divisao.y_train,
                              get_space("cash"), Budget(300), seed=0)
    otimizador = AlternatingGAPSO(fitness, seed=0, **calibrada)

    assert otimizador.nominal_cost == nominal_cost(calibrada)
    assert otimizador.nominal_cost == 297 <= 300
