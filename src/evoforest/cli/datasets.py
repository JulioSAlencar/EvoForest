"""`evoforest datasets` -- o catalogo de bases e a verificacao dos IDs.

Sem flags, lista o catalogo (config/datasets.yaml) sem tocar na rede: e a
resposta para "que bases eu posso passar em --dataset?".

Com --verify, CONSULTA o OpenML e confere numero de instancias, atributos e
classes contra o bloco `expected` de cada base. Motivo de existir: IDs de base
ditados de memoria por qualquer fonte nao sao confiaveis, e resolver uma base
POR NOME pode devolver uma versao diferente da pretendida. Um ID so vira
verdade do projeto depois de verificado, fixado no YAML e versionado.

    evoforest datasets                 # lista o catalogo, offline
    evoforest datasets --verify        # confere tudo contra o OpenML
    evoforest datasets --verify --write    # preenche os openml_id que faltam
    evoforest datasets --verify --markdown # tabela pronta para colar
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

from ..catalog import DEFAULT_CONFIG
from ..data import load_openml, load_sklearn


CC18_STUDY = "https://api.openml.org/api/v1/json/study/99"


def cc18_ids() -> set[int]:
    """IDs do OpenML-CC18 (study 99).

    Sete das dez bases do catalogo vem do CC18. Isso e verificavel, entao e
    verificado: resolver uma base POR NOME pode devolver uma versao que nao
    pertence ao CC18 (foi o que aconteceu com climate-model-simulation-crashes,
    cuja versao 1 esta fora e cuja versao do CC18 e a 40994). Sem esta
    checagem, a afirmacao de proveniencia ficaria falsa sem que ninguem
    percebesse.

    Falha de rede devolve conjunto vazio: a checagem e informativa, nao pode
    derrubar a resolucao das bases.
    """
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(CC18_STUDY, timeout=90) as resposta:
            estudo = json.loads(resposta.read())["study"]
        return {int(x) for x in estudo.get("data", {}).get("data_id", [])}
    except Exception as exc:  # noqa: BLE001 - rede falha de varias formas
        print(f"aviso: nao foi possivel consultar o CC18 ({exc})", file=sys.stderr)
        return set()


class DivergenciaDeBase(Exception):
    """A base carregada nao confere com o que config/datasets.yaml declara."""


def conferir(entry: dict, dataset, resumo: dict) -> list[str]:
    """Compara a base carregada com o bloco `expected` do YAML.

    Devolve a lista de divergencias, cada uma no formato exigido pelo
    protocolo: esperado, obtido e diferenca. NAO corrige nada em silencio.
    Uma base que mudou de forma e uma base diferente, e trocar de base sem
    perceber invalidaria a comparacao pareada entre metodos.
    """
    esperado = entry.get("expected") or {}
    if not esperado:
        return []

    import numpy as np

    obtido = {
        "n_samples": resumo["n_samples"],
        "n_features": resumo["n_features"],
        "n_classes": resumo["n_classes"],
    }
    contagens = np.bincount(np.asarray(dataset.y, dtype=int))
    contagens = contagens[contagens > 0]
    obtido["minority_count"] = int(contagens.min()) if contagens.size else 0

    divergencias = []
    for chave, valor_esperado in esperado.items():
        valor_obtido = obtido.get(chave)
        if valor_obtido is None:
            divergencias.append(
                f"{chave}: esperado={valor_esperado}  obtido=<nao verificavel>  "
                f"diferenca=chave desconhecida"
            )
        elif valor_obtido != valor_esperado:
            divergencias.append(
                f"{chave}: esperado={valor_esperado}  obtido={valor_obtido}  "
                f"diferenca={valor_obtido - valor_esperado:+d}"
            )

    # O alvo nao e conferido aqui: para ARFF local, load_arff ja levanta
    # KeyError se `target` nao estiver entre os atributos declarados, e o
    # numero de preditores conferido acima so fecha se a coluna certa tiver
    # sido retirada de X.
    return divergencias


def describe(entry: dict, cc18: set[int]) -> dict:
    """Carrega a base e devolve as estatisticas da tabela de bases.

    Levanta DivergenciaDeBase se a base nao conferir com o bloco `expected`.
    """
    name = entry["name"]
    if entry.get("source") == "sklearn":
        dataset = load_sklearn(name)
    else:
        dataset = load_openml(name, data_id=entry.get("openml_id"))
    resumo = dataset.summary()
    resumo["cc18"] = bool(resumo["openml_id"] and resumo["openml_id"] in cc18)
    resumo["local"] = resumo["source"] == "arff_local"

    divergencias = conferir(entry, dataset, resumo)
    if divergencias:
        raise DivergenciaDeBase(
            f"{name} nao confere com config/datasets.yaml:\n    "
            + "\n    ".join(divergencias)
        )
    return resumo | {"role": entry.get("role", "")}


def write_ids(config_text: str, resolved: dict[str, int | None]) -> str:
    """Preenche os campos openml_id preservando comentarios e formatacao.

    Edicao linha a linha de proposito: reescrever o YAML com yaml.dump
    apagaria os comentarios do arquivo, e eles sao parte da documentacao do
    experimento.
    """
    lines = config_text.splitlines(keepends=True)
    current: str | None = None
    for i, line in enumerate(lines):
        match = re.match(r"^\s*-\s*name:\s*(\S+)", line)
        if match:
            current = match.group(1)
            continue
        if current and re.match(r"^\s*openml_id:\s*$", line):
            data_id = resolved.get(current)
            if data_id is not None:
                indent = line[: len(line) - len(line.lstrip())]
                lines[i] = f"{indent}openml_id: {data_id}\n"
    return "".join(lines)


def add_parser(subparsers) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "datasets",
        help="lista o catalogo de bases e verifica os IDs do OpenML",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--verify", action="store_true",
                        help="consulta o OpenML e confere cada base "
                             "(baixa os dados; pode demorar)")
    parser.add_argument("--write", action="store_true",
                        help="grava os openml_id resolvidos no YAML (implica --verify)")
    parser.add_argument("--markdown", action="store_true",
                        help="imprime a tabela em Markdown")
    parser.set_defaults(_execute=execute)
    return parser


def listar(config: dict) -> int:
    """Listagem offline: o que `--dataset` aceita, sem tocar na rede."""
    entradas = config.get("datasets", [])
    if not entradas:
        print("catalogo vazio.")
        return 1
    largura = max(len(e["name"]) for e in entradas)
    print(f"{len(entradas)} bases no catalogo "
          f"(use `evoforest datasets --verify` para conferir contra o OpenML)\n")
    for e in entradas:
        origem = ("sklearn" if e.get("source") == "sklearn"
                  else f"openml:{e.get('openml_id', '?')}")
        esperado = e.get("expected") or {}
        forma = (f"{esperado.get('n_samples', '?')}x{esperado.get('n_features', '?')}, "
                 f"{esperado.get('n_classes', '?')} classes")
        print(f"  {e['name']:<{largura}}  {origem:<14} {forma:<26} {e.get('role', '')}")
    print(f"\nBases fora do catalogo: --openml-id <id>, ou --csv <arquivo>.")
    return 0


def execute(args) -> int:
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"catalogo nao encontrado: {config_path}", file=sys.stderr)
        return 1
    config_text = config_path.read_text()
    config = yaml.safe_load(config_text)

    if not (args.verify or args.write or args.markdown):
        return listar(config)

    cc18 = cc18_ids()
    rows, resolved, falhas = [], {}, []
    for entry in config["datasets"]:
        name = entry["name"]
        print(f"consultando {name} ...", end=" ", flush=True)
        try:
            info = describe(entry, cc18)
        except DivergenciaDeBase as exc:
            # Divergencia de forma NAO e falha transitoria: e a base errada.
            print("DIVERGENCIA")
            print(f"  {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - rede/OpenML falham de varias formas
            print(f"FALHOU ({type(exc).__name__}: {exc})")
            falhas.append(name)
            continue
        rows.append(info)
        resolved[name] = info["openml_id"]
        print(f"ok  id={info['openml_id']}  n={info['n_samples']} "
              f"d={info['n_features']} c={info['n_classes']} "
              f"ir={info['imbalance_ratio']}"
              f"{'  [CC18]' if info['cc18'] else ''}"
              f"{'  [local]' if info['local'] else ''}")

    if not rows:
        print("\nnenhuma base resolvida.", file=sys.stderr)
        return 1

    if args.markdown:
        print("\n| Base | ID OpenML | CC18 | Origem | Amostras | Atributos | Classes | Desbal. | Papel |")
        print("|---|---:|:---:|:---:|---:|---:|---:|---:|---|")
        for r in rows:
            ident = r["openml_id"] if r["openml_id"] else "sklearn"
            origem = "ARFF local" if r["local"] else r["source"]
            print(f"| {r['name']} | {ident} | {'sim' if r['cc18'] else '—'} | {origem} "
                  f"| {r['n_samples']} | {r['n_features']} "
                  f"| {r['n_classes']} | {r['imbalance_ratio']} | {r['role']} |")

    if args.write:
        updated = write_ids(config_text, resolved)
        config_path.write_text(updated)
        print(f"\nIDs gravados em {config_path}")
        print("REVISE o diff e versione o arquivo: e isso que torna o "
              "experimento reproduzivel por terceiros.")

    if falhas:
        print(f"\nbases NAO resolvidas: {', '.join(falhas)}", file=sys.stderr)
        print("resolva antes de rodar o lote completo.", file=sys.stderr)
        return 1
    return 0
