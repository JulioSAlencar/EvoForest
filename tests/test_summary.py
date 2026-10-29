"""Resumo HTML/CSV: le JSON gravados, nao treina nada."""

from __future__ import annotations

import csv
import json

from evoforest.summary import load_runs, reference_run, write_summary


def _grava(pasta, otimizador, semente, cv, ba, variaveis, modelo="cash"):
    payload = {
        "dataset": {"name": "base_x", "n_samples": 100, "n_features": 4,
                    "n_classes": 2},
        "model": modelo, "optimizer": otimizador, "seed": semente,
        "budget": {"max_evaluations": 30, "used": 30},
        "elapsed_seconds": 1.5,
        "holdout": {
            "metrics": {"balanced_accuracy": ba, "f1_macro": ba, "roc_auc": None},
            "selected_model": "lightgbm",
            "best_params": {"n_estimators": 100, "learning_rate": 0.05},
            "selected_features": variaveis,
            "n_features_selected": len(variaveis), "n_features_total": 4,
            "cv_fitness": cv,
        },
        "history": [],
    }
    (pasta / f"base_x__{modelo}__{otimizador}__seed{semente}.json").write_text(
        json.dumps(payload))


def test_resumo_gera_html_e_csv(tmp_path):
    _grava(tmp_path, "ga_pso", 0, cv=0.90, ba=0.80, variaveis=["a", "b"])
    _grava(tmp_path, "ga_pso", 1, cv=0.85, ba=0.95, variaveis=["a", "c"])
    _grava(tmp_path, "random_search", 0, cv=0.88, ba=0.82,
           variaveis=["a", "b", "c", "d"], modelo="random_forest")
    (tmp_path / "lixo.json").write_text("{}")  # nao e resultado: ignorado

    runs = load_runs(tmp_path)
    assert len(runs) == 3
    assert {r.method for r in runs} == {"ga_pso", "random_search [random_forest]"}

    # referencia pelo fitness em CV, nunca pelo holdout
    ref = reference_run(runs)
    assert (ref.method, ref.seed) == ("ga_pso", 0)

    html_path, csv_path = write_summary(tmp_path)
    html = html_path.read_text()
    assert "base_x" in html and "learning_rate=0.05" in html

    linhas = list(csv.DictReader(csv_path.open()))
    assert len(linhas) == 3
    marcadas = [l for l in linhas if l["referencia_da_base"] == "sim"]
    assert len(marcadas) == 1 and marcadas[0]["semente"] == "0"


def test_pasta_vazia_nao_gera_nada(tmp_path):
    assert write_summary(tmp_path) is None
    assert not (tmp_path / "resumo.html").exists()
