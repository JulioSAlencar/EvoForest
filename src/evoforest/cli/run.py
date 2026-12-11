"""`evoforest run` -- uma execucao: uma base, um otimizador, uma semente.

Por padrao roda o METODO PROPOSTO (GA+PSO alternado) em modo CASH, com a
parametrizacao derivada do orcamento. Os baselines existem para comparacao e
sao acessiveis por --optimizer, mas nao sao o caminho padrao: quem quer um
modelo bom para os seus dados nao precisa rodar os cinco.

    evoforest run --dataset breast_cancer
    evoforest run --csv meus_dados.csv --target classe --export-model modelo.joblib
    evoforest run --dataset adult --optimizer random_search --budget 100
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np

from ..budget import Budget
from ..catalog import load_protocol
from ..data import load_dataset, make_split
from ..fitness import FitnessFunction
from ..optimizers import REGISTRY
from ..search_spaces import get_space
from ..summary import write_summary
from ..tuning import Config, is_substantive, nominal_cost, recommend

log = logging.getLogger("evoforest.run")


def set_global_seed(seed: int) -> None:
    """Reprodutibilidade: uma semente unica alimenta todo componente que
    sorteia numeros."""
    random.seed(seed)
    np.random.seed(seed)


def add_parser(subparsers) -> argparse.ArgumentParser:
    protocol = load_protocol()
    parser = subparsers.add_parser(
        "run",
        help="otimiza variaveis + algoritmo + hiperparametros numa base",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    fonte = parser.add_argument_group("de onde vem a base")
    fonte.add_argument("--dataset", default=None,
                       help="nome no catalogo (config/datasets.yaml) ou base "
                            "do scikit-learn: breast_cancer, wine, digits")
    fonte.add_argument("--csv", default=None,
                       help="seus proprios dados; separador detectado sozinho")
    fonte.add_argument("--target", default=None,
                       help="com --csv: coluna do rotulo (default: a ultima)")
    fonte.add_argument("--sep", default=None,
                       help="com --csv: forcar o separador, ex.: ';'")
    fonte.add_argument("--openml-id", type=int, default=None,
                       help="base do OpenML fora do catalogo, por ID")
    fonte.add_argument("--max-samples", type=int, default=None,
                       help="subamostragem estratificada, para bases grandes")

    busca = parser.add_argument_group("como buscar")
    busca.add_argument("--optimizer", default="ga_pso", choices=sorted(REGISTRY),
                       help="default: ga_pso, o metodo proposto")
    busca.add_argument("--model", default=protocol.get("mode", "cash"),
                       choices=["cash", "random_forest", "xgboost", "lightgbm"],
                       help="'cash' deixa a busca escolher tambem o algoritmo")
    busca.add_argument("--budget", type=int, default=protocol.get("budget", 300),
                       help="orcamento de avaliacoes, igual para todo metodo")
    busca.add_argument("--seed", type=int, default=0)
    busca.add_argument("--alpha", type=float, default=protocol.get("alpha", 0.01),
                       help="peso da penalizacao pelo numero de variaveis")
    busca.add_argument("--cv-folds", type=int, default=protocol.get("cv_folds"),
                       help="default: 5 folds, ou 3 se a base tiver >5000 amostras")
    busca.add_argument("--joint", action="store_true",
                       help="random_search: busca conjunta em vez de so HPO")
    busca.add_argument("--optimizer-params", default=None,
                       help='JSON com parametros do otimizador, ex.: '
                            '\'{"n_cycles":4,"ga_population":14}\'. Sem esta '
                            'flag, o ga_pso deriva a configuracao do orcamento.')

    saida = parser.add_argument_group("o que sai")
    saida.add_argument("--results-dir", default="results",
                       help="onde gravar o JSON da execucao (default: results/)")
    saida.add_argument("--export-model", default=None,
                       help="grava o modelo treinado (.joblib) pronto para usar")
    saida.add_argument("--no-json", action="store_true",
                       help="nao grava o JSON; so imprime o resumo")
    saida.add_argument("--no-summary", action="store_true",
                       help="nao atualiza resumo.html/resumo.csv na pasta de "
                            "resultados")
    parser.set_defaults(_execute=execute)
    return parser


def resolve_optimizer_params(args) -> tuple[dict, str]:
    """Devolve (parametros, origem). A origem entra no JSON de resultado para
    que uma execucao antiga possa ser explicada sem adivinhacao."""
    if args.optimizer_params:
        params = json.loads(args.optimizer_params)
        return params, "informada por --optimizer-params"

    if args.optimizer != "ga_pso":
        return {}, "defaults do otimizador"

    # Os defaults do AlternatingGAPSO custam 526 submissoes: sob orcamento de
    # 300 a execucao seria interrompida no meio do terceiro ciclo, e o metodo
    # avaliado nao seria o metodo descrito. Derivar do orcamento evita isso
    # sem esconder a escolha: a configuracao vai para o log e para o JSON.
    config = recommend(args.budget)
    if not is_substantive(config):
        log.warning(
            "orcamento apertado: a maior configuracao que cabe em %d "
            "avaliacoes e %s. Com fases tao pequenas o GA+PSO se aproxima de "
            "amostragem aleatoria; considere --budget 300 ou mais.",
            args.budget, config.label(),
        )
    return config.as_dict(), f"derivada do orcamento de {args.budget} avaliacoes"


def execute(args) -> int:
    if not args.dataset and not args.csv:
        raise SystemExit(
            "informe a base: --dataset <nome> (ver `evoforest datasets`) "
            "ou --csv <arquivo>"
        )

    set_global_seed(args.seed)

    nome = args.dataset or Path(args.csv).stem
    dataset = load_dataset(
        nome,
        openml_id=args.openml_id,
        csv=args.csv,
        target=args.target,
        sep=args.sep,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    log.info("base: %s", dataset.summary())

    split = make_split(dataset, seed=args.seed)
    space = get_space(args.model)
    log.info("espaco de busca: %s", space.describe())

    params, origem = resolve_optimizer_params(args)
    if args.optimizer == "ga_pso" and params:
        custo = nominal_cost(params)
        log.info("parametrizacao GA+PSO (%s): %s", origem, _label(params))
        log.info("custo nominal: %d submissoes para um orcamento de %d",
                 custo, args.budget)
        if custo > args.budget:
            log.warning(
                "o custo nominal excede o orcamento: a busca sera interrompida "
                "no meio de um ciclo e nem todos os ciclos completam."
            )

    budget = Budget(args.budget)
    fitness = FitnessFunction(
        X_train=split.X_train,
        y_train=split.y_train,
        space=space,
        budget=budget,
        seed=args.seed,
        alpha=args.alpha,
        cv_folds=args.cv_folds,
    )

    kwargs = dict(params)
    if args.optimizer in ("random_search", "tpe") and args.joint:
        kwargs["optimize_features"] = True
    optimizer = REGISTRY[args.optimizer](fitness, seed=args.seed, **kwargs)

    log.info("iniciando %s com orcamento de %d avaliacoes",
             optimizer.name, args.budget)
    started = time.perf_counter()
    result = optimizer.run()
    elapsed = time.perf_counter() - started

    holdout = fitness.evaluate_holdout(
        split.X_test, split.y_test, result.best_mask, result.best_h
    )

    payload = {
        "dataset": dataset.summary(),
        "model": args.model,
        "optimizer": optimizer.name,
        "optimizer_params": params,
        "optimizer_params_origin": origem,
        "seed": args.seed,
        "alpha": args.alpha,
        "cv_folds": fitness.cv_folds,
        "budget": budget.to_dict(),
        "elapsed_seconds": round(elapsed, 2),
        "holdout": holdout,
        "optimizer_extra": result.extra,
        "history": fitness.history,
    }

    out_path = None
    if not args.no_json:
        results_dir = Path(args.results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{dataset.name}__{args.model}__{optimizer.name}__seed{args.seed}"
        out_path = results_dir / f"{stem}.json"
        out_path.write_text(json.dumps(payload, indent=2, default=str))
        if not args.no_summary:
            write_summary(results_dir)

    if args.export_model:
        export_model(fitness, dataset, holdout, result, Path(args.export_model))

    report(dataset, holdout, result, budget, elapsed, out_path, args)
    return 0


def export_model(fitness, dataset, holdout, result, path: Path) -> None:
    """Grava o modelo treinado com o que e preciso para usa-lo depois.

    Nao basta o pipeline: sem a lista de variaveis selecionadas e os nomes das
    classes, quem recebe o arquivo nao sabe que colunas passar nem o que o
    numero devolvido significa.
    """
    import joblib

    pipeline, model_name, params = fitness.fit_final(
        result.best_mask, result.best_h
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "selected_features": holdout["selected_features"],
            "class_names": dataset.class_names,
            "model": model_name,
            "params": params,
            "holdout_metrics": holdout["metrics"],
            "evoforest_version": _version(),
        },
        path,
    )
    log.info("modelo gravado em %s", path)


def _label(params: dict) -> str:
    """Rotulo legivel da parametrizacao, quando ela e uma configuracao
    completa do GA+PSO; caso contrario, o dicionario cru."""
    campos = {"n_cycles", "ga_population", "ga_generations",
              "pso_particles", "pso_iterations"}
    if campos <= set(params):
        return Config(**{k: params[k] for k in campos}).label()
    return json.dumps(params)


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("evoforest")
    except Exception:  # noqa: BLE001 - rodando do repositorio, sem instalar
        return "dev"


def report(dataset, holdout, result, budget, elapsed, out_path, args) -> None:
    metrics = holdout["metrics"]
    print()
    print(f"  base            {dataset.name}  "
          f"({dataset.n_samples} amostras, {dataset.n_features} variaveis, "
          f"{dataset.n_classes} classes)")
    print(f"  algoritmo       {holdout['selected_model']}")
    print(f"  variaveis       {holdout['n_features_selected']}/"
          f"{holdout['n_features_total']} selecionadas")
    print(f"  fitness (CV)    {result.best_fitness:.4f}")
    print(f"  holdout         acuracia balanceada {metrics['balanced_accuracy']:.4f}"
          + (f"  |  F1 macro {metrics['f1_macro']:.4f}"
             if metrics.get("f1_macro") is not None else ""))
    print(f"  orcamento       {budget.used}/{budget.max_evaluations} avaliacoes"
          f"  ({budget.cache_hits} cache hits)")
    if result.extra.get("cycles") is not None:
        print(f"  ciclos GA/PSO   {len(result.extra['cycles'])} completos")
    print(f"  tempo           {elapsed:.1f}s")
    if out_path:
        print(f"  resultado       {out_path}")
        if not args.no_summary:
            print(f"  resumo          {out_path.parent / 'resumo.html'}")
    if args.export_model:
        print(f"  modelo          {args.export_model}")
    print()
