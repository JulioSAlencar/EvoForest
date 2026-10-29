"""Dispatcher da linha de comando: `evoforest <subcomando>`.

    evoforest run        uma execucao: otimiza e devolve um modelo
    evoforest benchmark  lote de execucoes, para comparar metodos
    evoforest analyze    testes estatisticos sobre os JSON ja gravados
    evoforest summary    resumo legivel (HTML + CSV) dos JSON ja gravados
    evoforest datasets   catalogo de bases e verificacao dos IDs do OpenML
    evoforest calibrate  que parametrizacao do GA+PSO cabe no orcamento
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import analyze, benchmark, calibrate, datasets, run, summary

SUBCOMMANDS = [run, benchmark, analyze, summary, datasets, calibrate]

EPILOGO = """exemplos:
  evoforest run --dataset breast_cancer
  evoforest run --csv meus_dados.csv --target classe --export-model modelo.joblib
  evoforest run --dataset adult --optimizer random_search --budget 100
  evoforest benchmark --datasets breast_cancer --seeds 0,1,2
  evoforest analyze --results-dir results --out-dir analysis
  evoforest summary --results-dir results
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evoforest",
        description="Otimizacao conjunta de algoritmo, variaveis e "
                    "hiperparametros por GA + PSO alternado.",
        epilog=EPILOGO,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="store_true",
                        help="imprime a versao e sai")
    sub = parser.add_subparsers(dest="comando", metavar="<subcomando>")
    for module in SUBCOMMANDS:
        sp = module.add_parser(sub)
        # Verbosidade em todo subcomando, e nao so antes dele: `evoforest run
        # --quiet` e o que a pessoa escreve por instinto.
        grupo = sp.add_argument_group("saida")
        grupo.add_argument("-q", "--quiet", action="store_true",
                           help="so avisos e erros")
        grupo.add_argument("-v", "--verbose", action="store_true",
                           help="log de depuracao")
    return parser


def configure_logging(args) -> None:
    nivel = logging.INFO
    if getattr(args, "verbose", False):
        nivel = logging.DEBUG
    elif getattr(args, "quiet", False):
        nivel = logging.WARNING
    logging.basicConfig(
        level=nivel, format="%(asctime)s [%(levelname)s] %(message)s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "version", False):
        print(_version())
        return 0
    if not getattr(args, "_execute", None):
        parser.print_help()
        return 1

    configure_logging(args)
    try:
        return args._execute(args) or 0
    except KeyboardInterrupt:
        print("\ninterrompido.", file=sys.stderr)
        return 130
    except (KeyError, ValueError, FileNotFoundError) as exc:
        # Erro de uso: a mensagem basta, o traceback so atrapalha. Bugs de
        # verdade continuam subindo inteiros.
        print(f"erro: {exc}", file=sys.stderr)
        return 2


def _version() -> str:
    try:
        from importlib.metadata import version

        return f"evoforest {version('evoforest')}"
    except Exception:  # noqa: BLE001 - rodando do repositorio, sem instalar
        return "evoforest (dev)"


if __name__ == "__main__":
    sys.exit(main())
