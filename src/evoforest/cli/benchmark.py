"""`evoforest benchmark` -- roda varias combinacoes base x metodo x semente.

Serve para responder "o meu metodo e melhor do que a alternativa?", e nao
"que modelo eu levo para producao?" -- para a segunda pergunta basta
`evoforest run`.

O lote:
  - pula execucoes cujo JSON ja existe, entao pode ser interrompido e retomado;
  - roda cada execucao num processo separado, de modo que uma falha isolada
    nao derruba o lote inteiro;
  - imprime o custo nominal do ga_pso ANTES de gastar CPU e aborta se ele nao
    couber no orcamento;
  - mede o tempo real por avaliacao e projeta o custo do experimento completo.

    evoforest benchmark --pilot
    evoforest benchmark --datasets breast_cancer,credit-g --seeds 0,1,2
    evoforest benchmark --optimizers ga_pso,random_search_joint --budget 300
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

from ..catalog import load_catalog, load_protocol
from ..summary import write_summary
from ..tuning import nominal_cost, recommend

ALL_OPTIMIZERS = [
    "default",
    "grid_search",
    "random_search",
    "random_search_joint",
    "sequential_fs_hpo",
    "ga_pso",
]


def add_parser(subparsers) -> argparse.ArgumentParser:
    protocol = load_protocol()
    parser = subparsers.add_parser(
        "benchmark",
        help="lote de execucoes para comparar metodos",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pilot", action="store_true",
                        help="atalho: breast_cancer, 1 semente, orcamento 60")
    parser.add_argument("--datasets", default="breast_cancer",
                        help="nomes separados por virgula")
    parser.add_argument("--optimizers", default=",".join(ALL_OPTIMIZERS))
    parser.add_argument("--seeds", default=",".join(
        str(s) for s in protocol.get("seeds", [0])))
    parser.add_argument("--model", default=protocol.get("mode", "cash"))
    parser.add_argument("--budget", type=int, default=protocol.get("budget", 300))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--config", default=None,
                        help="catalogo de bases (default: config/datasets.yaml)")
    parser.add_argument("--ga-pso-params", default=None,
                        help="JSON com a parametrizacao do ga_pso; sem isto, "
                             "e derivada do orcamento")
    parser.add_argument("--full-datasets", type=int, default=10,
                        help="quantas bases teria o experimento completo (projecao)")
    parser.add_argument("--full-seeds", type=int, default=3)
    parser.add_argument("--full-budget", type=int, default=300)
    parser.set_defaults(_execute=execute)
    return parser


def result_path(results_dir: Path, dataset: str, model: str,
                optimizer: str, seed: int) -> Path:
    return results_dir / f"{dataset}__{model}__{optimizer}__seed{seed}.json"


def run_one(dataset: str, openml_id: int | None, model: str, optimizer: str,
            seed: int, budget: int, results_dir: Path,
            max_samples: int | None,
            ga_pso_params: dict | None = None) -> tuple[str, float]:
    """Retorna (status, segundos). status: ok | skip | erro."""
    out = result_path(results_dir, dataset, model, optimizer, seed)
    if out.exists():
        return "skip", 0.0

    cmd = [
        sys.executable, "-m", "evoforest", "run",
        "--dataset", dataset,
        "--model", model,
        "--optimizer",
        "random_search" if optimizer == "random_search_joint" else optimizer,
        "--budget", str(budget),
        "--seed", str(seed),
        "--results-dir", str(results_dir),
        "--quiet",
        # o lote gera o resumo uma vez so, no fim
        "--no-summary",
    ]
    if optimizer == "random_search_joint":
        cmd.append("--joint")
    if optimizer == "ga_pso" and ga_pso_params:
        cmd += ["--optimizer-params", json.dumps(ga_pso_params)]
    if openml_id:
        cmd += ["--openml-id", str(openml_id)]
    if max_samples:
        cmd += ["--max-samples", str(max_samples)]

    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - started

    if proc.returncode != 0:
        print(proc.stderr[-1200:], file=sys.stderr)
        return "erro", elapsed
    return "ok", elapsed


def execute(args) -> int:
    if args.pilot:
        args.datasets, args.seeds, args.budget = "breast_cancer", "0", 60

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    optimizers = [o.strip() for o in args.optimizers.split(",") if o.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_catalog(args.config)
    faltando_id = [
        d for d in datasets
        if d in catalog and catalog[d].source == "openml" and not catalog[d].openml_id
    ]
    if faltando_id:
        print(
            f"ERRO: sem openml_id para {', '.join(faltando_id)}.\n"
            f"Rode `evoforest datasets --write` e versione o catalogo antes "
            f"de executar o lote.",
            file=sys.stderr,
        )
        return 2

    if args.ga_pso_params:
        ga_pso_params = json.loads(args.ga_pso_params)
        origem = "informada por --ga-pso-params"
    else:
        ga_pso_params = recommend(args.budget).as_dict()
        origem = f"derivada do orcamento de {args.budget}"

    combos = list(itertools.product(datasets, optimizers, seeds))
    print(f"{len(combos)} execucoes | modelo={args.model} | "
          f"orcamento={args.budget}")

    if "ga_pso" in optimizers:
        custo = nominal_cost(ga_pso_params)
        detalhe = (f"{ga_pso_params['n_cycles']}c x "
                   f"(GA {ga_pso_params['ga_population']}x{ga_pso_params['ga_generations']}"
                   f" + PSO {ga_pso_params['pso_particles']}x{ga_pso_params['pso_iterations']})")
        print(f"ga_pso: {detalhe} | nominal={custo} | {origem}")
        if custo > args.budget:
            # Falhar alto e barato; descobrir depois de horas de CPU nao e.
            print(
                f"\nERRO: a parametrizacao do ga_pso custa {custo} submissoes "
                f"nominais e nao cabe em {args.budget} avaliacoes.\n"
                f"A execucao seria interrompida no meio de um ciclo, sem "
                f"completar a alternancia GA/PSO.\n"
                f"Sugestao para este orcamento: "
                f"{recommend(args.budget).as_json()}",
                file=sys.stderr,
            )
            return 2
    print()

    total_time = 0.0
    total_evals = 0
    counts = {"ok": 0, "skip": 0, "erro": 0}
    problemas_config: list[tuple[str, int, dict]] = []

    for i, (dataset, optimizer, seed) in enumerate(combos, 1):
        label = f"[{i}/{len(combos)}] {dataset} | {optimizer} | seed {seed}"
        print(f"{label:<58}", end="", flush=True)

        entry = catalog.get(dataset)
        status, elapsed = run_one(
            dataset,
            entry.openml_id if entry else None,
            args.model, optimizer, seed, args.budget, results_dir,
            args.max_samples or (entry.max_samples if entry else None),
            ga_pso_params=ga_pso_params,
        )
        counts[status] += 1

        if status == "ok":
            path = result_path(results_dir, dataset, args.model, optimizer, seed)
            data = json.loads(path.read_text())
            evals = data["budget"]["used"]
            ba = data["holdout"]["metrics"]["balanced_accuracy"]
            total_time += elapsed
            total_evals += evals
            sufixo = ""
            if optimizer == "ga_pso":
                # Confere a configuracao EFETIVA gravada pelo otimizador, e nao
                # a que foi pedida: e a unica leitura que prova o que rodou.
                efetiva = data.get("optimizer_extra", {}).get("config", {})
                ciclos = data.get("optimizer_extra", {}).get("cycles_completed")
                divergiu = [
                    k for k, v in ga_pso_params.items() if efetiva.get(k) != v
                ]
                sufixo = f"  {ciclos}/{ga_pso_params['n_cycles']} ciclos"
                if divergiu or not efetiva:
                    problemas_config.append((dataset, seed, efetiva))
                    sufixo += "  <<< CONFIG DIVERGENTE"
            print(f"{elapsed:7.1f}s  {evals:>4} aval.  BA={ba:.4f}  "
                  f"{data['holdout']['selected_model']}{sufixo}")
        elif status == "skip":
            print("   ja existia")
        else:
            print(f"   {status}")

    print("\n" + "=" * 62)
    print(f"concluidas: {counts['ok']} | ja existiam: {counts['skip']} | "
          f"erros: {counts['erro']}")
    resumo = write_summary(results_dir)
    if resumo:
        print(f"resumo: {resumo[0]}  (e {resumo[1].name})")

    if problemas_config:
        print(
            f"\nERRO: {len(problemas_config)} execucao(oes) de ga_pso gravaram "
            f"configuracao diferente da pedida:",
            file=sys.stderr,
        )
        for base, semente, efetiva in problemas_config:
            enxuta = {k: efetiva.get(k) for k in ga_pso_params}
            print(f"  {base} seed {semente}: {enxuta}", file=sys.stderr)
        print(
            f"  esperado: {json.dumps(ga_pso_params)}\n"
            f"  Descarte esses JSON e reexecute antes de analisar.",
            file=sys.stderr,
        )

    if total_evals:
        per_eval = total_time / total_evals
        print(f"tempo medio por avaliacao: {per_eval:.2f} s")

        n_runs = args.full_datasets * len(ALL_OPTIMIZERS) * args.full_seeds
        projected = n_runs * args.full_budget * per_eval
        print(
            f"\nPROJECAO do experimento completo\n"
            f"  {args.full_datasets} bases x {len(ALL_OPTIMIZERS)} otimizadores "
            f"x {args.full_seeds} sementes x {args.full_budget} avaliacoes\n"
            f"  = {n_runs * args.full_budget:,} avaliacoes"
            f"  ~ {projected/3600:.1f} horas de CPU"
        )
        if projected / 3600 > 100:
            print(
                "\n  ATENCAO: acima de 100 horas. Antes de disparar, reduza o\n"
                "  orcamento, o numero de sementes, ou rode apenas um\n"
                "  subconjunto dos otimizadores."
            )
    return 0 if counts["erro"] == 0 else 1
