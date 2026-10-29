"""`evoforest summary` -- resumo legivel (HTML + CSV) dos JSON ja gravados.

Gerado automaticamente ao fim de `evoforest run` e `evoforest benchmark`; este
subcomando existe para refaze-lo sobre qualquer pasta de resultados, inclusive
as antigas, sem treinar nenhum modelo.

    evoforest summary                              # results/
    evoforest summary --results-dir paper/results
"""

from __future__ import annotations

import argparse
import sys

from ..summary import write_summary


def add_parser(subparsers) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "summary",
        help="resumo legivel (HTML + CSV) dos resultados ja gravados",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", default="results",
                        help="pasta com os JSON das execucoes")
    parser.add_argument("--out-dir", default=None,
                        help="onde gravar resumo.html/resumo.csv "
                             "(default: a propria --results-dir)")
    parser.set_defaults(_execute=execute)
    return parser


def execute(args) -> int:
    saida = write_summary(args.results_dir, args.out_dir)
    if saida is None:
        print(f"nenhum resultado em {args.results_dir}.", file=sys.stderr)
        return 1
    html_path, csv_path = saida
    print(f"resumo: {html_path}\n        {csv_path}")
    return 0
