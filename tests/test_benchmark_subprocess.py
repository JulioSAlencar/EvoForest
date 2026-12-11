"""Os subprocessos do benchmark tem de rodar a MESMA copia do evoforest.

Regressao: com uma instalacao editavel de outro checkout no user-site,
`sys.executable -m evoforest` importava a outra copia (sem Optuna) e todas as
execucoes de tpe/tpe_joint falhavam com ModuleNotFoundError.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from evoforest.cli import benchmark


def test_package_root_e_a_copia_deste_checkout():
    assert benchmark.PACKAGE_DIR == RAIZ / "src" / "evoforest"
    import evoforest
    assert Path(evoforest.__file__).resolve().parent == benchmark.PACKAGE_DIR


def test_child_env_poe_a_raiz_do_pacote_primeiro(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/outra/copia/src", ""]))
    partes = benchmark.child_env()["PYTHONPATH"].split(os.pathsep)
    assert partes[0] == str(benchmark.PACKAGE_ROOT)
    assert "/outra/copia/src" in partes


@pytest.mark.parametrize("otimizador,esperado", [
    ("tpe", "tpe"), ("tpe_joint", "tpe"), ("ga_pso", "ga_pso"),
])
def test_run_one_usa_mesmo_interpretador_e_mesma_copia(otimizador, esperado,
                                                       tmp_path):
    capturado = {}

    class ProcFalso:
        returncode = 0
        stdout = stderr = ""

    def fake_run(cmd, **kwargs):
        capturado["cmd"], capturado["kwargs"] = cmd, kwargs
        return ProcFalso()

    original = benchmark.subprocess.run
    benchmark.subprocess.run = fake_run
    try:
        benchmark.run_one("breast_cancer", None, "cash", otimizador, 0, 300,
                          tmp_path, None)
    finally:
        benchmark.subprocess.run = original

    cmd, kwargs = capturado["cmd"], capturado["kwargs"]
    assert cmd[:3] == [sys.executable, "-m", "evoforest"]
    assert cmd[cmd.index("--optimizer") + 1] == esperado
    assert ("--joint" in cmd) == otimizador.endswith("_joint")
    env = kwargs["env"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(benchmark.PACKAGE_ROOT)


def test_filho_real_importa_a_mesma_copia_mesmo_com_outra_no_path(tmp_path):
    """Simula a copia antiga: um `evoforest` falso no PYTHONPATH herdado."""
    falso = tmp_path / "evoforest"
    falso.mkdir()
    (falso / "__init__.py").write_text("COPIA_ERRADA = True\n")
    env_antigo = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(tmp_path)
    try:
        env = benchmark.child_env()
    finally:
        if env_antigo is None:
            del os.environ["PYTHONPATH"]
        else:
            os.environ["PYTHONPATH"] = env_antigo

    proc = subprocess.run(
        [sys.executable, "-c", "import evoforest; print(evoforest.__file__)"],
        capture_output=True, text=True, env=env, cwd=tmp_path.parent,
    )
    assert proc.returncode == 0, proc.stderr
    carregado = Path(proc.stdout.strip()).resolve()
    assert carregado == (benchmark.PACKAGE_DIR / "__init__.py").resolve()


def test_preflight_real_passa_e_ve_o_optuna_quando_ha_tpe():
    pytest.importorskip("optuna")
    assert benchmark.preflight(["tpe", "tpe_joint"]) == []


def _preflight_com_resposta(info: dict, otimizadores: list[str]) -> list[str]:
    class Proc:
        returncode = 0
        stdout = json.dumps(info) + "\n"
        stderr = ""

    original = benchmark.subprocess.run
    benchmark.subprocess.run = lambda *a, **k: Proc()
    try:
        return benchmark.preflight(otimizadores)
    finally:
        benchmark.subprocess.run = original


def test_preflight_acusa_copia_divergente():
    problemas = _preflight_com_resposta(
        {"executable": "/usr/bin/python3",
         "evoforest": "/outro/checkout/src/evoforest/__init__.py",
         "optuna": "5.1.0"},
        ["ga_pso"],
    )
    assert len(problemas) == 1 and "/outro/checkout" in problemas[0]


def test_preflight_acusa_optuna_ausente_so_quando_ha_tpe():
    info = {"executable": sys.executable,
            "evoforest": str(benchmark.PACKAGE_DIR / "__init__.py"),
            "optuna": None,
            "optuna_error": "ModuleNotFoundError(\"No module named 'optuna'\")"}
    assert _preflight_com_resposta(info, ["ga_pso", "random_search"]) == []
    problemas = _preflight_com_resposta(info, ["tpe_joint"])
    assert len(problemas) == 1 and "Optuna" in problemas[0]


def test_aviso_de_checkout_alheio(tmp_path):
    outro = tmp_path / "src" / "evoforest"
    outro.mkdir(parents=True)
    (outro / "__init__.py").write_text("")
    assert benchmark.foreign_checkout_warning(tmp_path) is not None
    assert benchmark.foreign_checkout_warning(RAIZ) is None
    assert benchmark.foreign_checkout_warning(tmp_path / "src") is None
