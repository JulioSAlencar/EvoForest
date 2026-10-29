"""`evoforest calibrate` -- que parametrizacao do GA+PSO cabe no orcamento.

NAO executa modelos: e aritmetica sobre a estrutura de laco real do
otimizador (ver evoforest/tuning.py). Serve para dois casos:

  - conferir o que `evoforest run` vai usar num dado orcamento, antes de
    gastar CPU;
  - escolher outra configuracao a mao, sabendo o que cabe.

    evoforest calibrate                    # orcamento 300
    evoforest calibrate --budget 1000 --top 10
"""

from __future__ import annotations

import argparse

from ..tuning import (
    DEFAULTS,
    Config,
    families,
    feasible,
    is_substantive,
    recommend,
)


def add_parser(subparsers) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "calibrate",
        help="deriva a parametrizacao do GA+PSO para um orcamento",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--top", type=int, default=6,
                        help="quantas configuracoes mostrar por familia")
    parser.add_argument("--json", action="store_true",
                        help="imprime so a configuracao recomendada, em JSON, "
                             "pronta para --optimizer-params")
    parser.set_defaults(_execute=execute)
    return parser


def execute(args) -> int:
    escolhida = recommend(args.budget)

    if args.json:
        print(escolhida.as_json())
        return 0

    padrao = Config(**DEFAULTS)
    print(f"DEFAULTS DA CLASSE: {padrao.label()}")
    print(f"  nominal = 1 + {padrao.n_cycles}*({padrao.ga_per_cycle} + "
          f"{padrao.pso_per_cycle}) = {padrao.nominal} submissoes", end="")
    if padrao.nominal > args.budget:
        print(f"  >  orcamento {args.budget}")
        print(f"  => seria interrompido no meio de um ciclo; por isso "
              f"`evoforest run` nao os usa.\n")
    else:
        print(f"  <= orcamento {args.budget}\n")

    print(f"RECOMENDADA para {args.budget} avaliacoes: {escolhida.label()}")
    print(f"  nominal {escolhida.nominal} | uso minimo {escolhida.min_usage} "
          f"| GA {escolhida.ga_share:.0%} do ciclo")
    print(f"  --optimizer-params '{escolhida.as_json()}'")
    if not is_substantive(escolhida):
        print("  AVISO: orcamento apertado. Com fases deste tamanho o GA+PSO\n"
              "  se aproxima de amostragem aleatoria; considere um orcamento\n"
              "  de 300 avaliacoes ou mais.")
    print()

    candidatas = feasible(args.budget)
    print(f"{len(candidatas)} configuracoes cabem em {args.budget} avaliacoes "
          f"com fases substantivas e ga_share em [0.40, 0.70]\n")

    cab = (f"{'configuracao':<40} {'GA/ciclo':>8} {'PSO/ciclo':>9} "
           f"{'nominal':>7} {'uso min':>7} {'GA%':>5}")
    for nome, grupo in families(candidatas).items():
        # ordena por ciclos (desc) e depois por uso do orcamento (desc): quanto
        # mais perto do teto, menos orcamento fica sem uso
        grupo = sorted(grupo, key=lambda c: (-c.n_cycles, -c.nominal))
        print(f"--- familia {nome}: {len(grupo)} configuracoes ---")
        print(cab)
        for c in grupo[: args.top]:
            marca = "  <= recomendada" if c == escolhida else ""
            print(f"{c.label():<40} {c.ga_per_cycle:>8} {c.pso_per_cycle:>9} "
                  f"{c.nominal:>7} {c.min_usage:>7} {c.ga_share:>5.0%}{marca}")
        print()
    return 0
