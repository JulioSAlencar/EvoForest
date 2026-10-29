"""Catalogo de bases: resolve um NOME em como carregar aquela base.

Existe para que a linha de comando aceite `--dataset adult` sem exigir que o
usuario decore o ID do OpenML. Nomes do OpenML nao sao unicos nem estaveis,
entao resolver por nome na hora da execucao nao seria reproduzivel: o
catalogo fixa o ID, e o YAML e versionado junto com o codigo.

Bases fora do catalogo continuam acessiveis por `--openml-id`, por
`--csv` ou pelo diretorio de bases locais.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Raiz do projeto quando rodando a partir do repositorio. Sobrescrevivel para
# quem instalou o pacote e mantem seu proprio catalogo.
DEFAULT_CONFIG = Path(
    os.environ.get(
        "EVOFOREST_CONFIG",
        Path(__file__).resolve().parents[2] / "config" / "datasets.yaml",
    )
)

SKLEARN_DATASETS = {"breast_cancer", "wine", "digits"}


@dataclass(frozen=True)
class Entry:
    name: str
    source: str = "openml"
    openml_id: int | None = None
    max_samples: int | None = None
    role: str = ""
    expected: dict | None = None


def load_catalog(config_path: Path | str | None = None) -> dict[str, Entry]:
    """Le o YAML de bases. Ausente ou ilegivel => catalogo vazio, e a CLI
    segue funcionando com as bases do scikit-learn, `--openml-id` e `--csv`."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    config = yaml.safe_load(path.read_text()) or {}
    entries = {}
    for item in config.get("datasets", []):
        name = item.get("name")
        if not name:
            continue
        entries[name] = Entry(
            name=name,
            source=item.get("source", "openml"),
            openml_id=item.get("openml_id"),
            max_samples=item.get("max_samples"),
            role=item.get("role", ""),
            expected=item.get("expected"),
        )
    return entries


def load_protocol(config_path: Path | str | None = None) -> dict:
    """Protocolo experimental declarado no YAML (orcamento, sementes, alpha).

    A CLI usa estes valores como default quando o usuario nao passa nada, de
    modo que rodar sem flags reproduza o protocolo do benchmark.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    config = yaml.safe_load(path.read_text()) or {}
    return config.get("protocol", {}) or {}


def resolve(name: str, openml_id: int | None = None,
            config_path: Path | str | None = None) -> Entry:
    """Como carregar a base de nome `name`.

    Precedencia: --openml-id explicito > catalogo > base do scikit-learn.
    Um nome desconhecido sem ID levanta erro com a lista do que existe, em vez
    de tentar adivinhar e baixar a base errada.
    """
    if openml_id is not None:
        return Entry(name=name, source="openml", openml_id=openml_id)

    catalog = load_catalog(config_path)
    if name in catalog:
        return catalog[name]
    if name in SKLEARN_DATASETS:
        return Entry(name=name, source="sklearn")

    conhecidas = sorted(set(catalog) | SKLEARN_DATASETS)
    raise KeyError(
        f"base '{name}' nao esta no catalogo. Bases conhecidas: "
        f"{', '.join(conhecidas)}.\n"
        f"Para uma base do OpenML fora do catalogo use --openml-id; "
        f"para um arquivo seu use --csv meu_arquivo.csv --target coluna."
    )
