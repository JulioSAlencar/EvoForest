"""`evoforest analyze` -- analise estatistica dos resultados ja gravados.

NAO reexecuta modelos: le os JSON produzidos por `evoforest run` /
`evoforest benchmark` e produz:

  - tabela de ablacao por base;
  - teste de Friedman (bloco = BASE, tratamento = metodo);
  - pos-hoc de Nemenyi com diferenca critica;
  - comparacoes pareadas de Wilcoxon com correcao de Holm;
  - metrica de eficiencia: avaliacoes ate 95% do proprio melhor fitness;
  - curvas de convergencia (x = avaliacoes acumuladas);
  - diagrama de Critical Difference.

AGREGACAO DAS SEMENTES, ponto em que e facil errar. As tres execucoes por
configuracao sao agregadas pela MEDIA dentro de cada base ANTES do Friedman.
O numero de blocos e o numero de bases (N = 10), nao o numero de execucoes.
Tratar cada execucao como bloco independente inflaria N artificialmente e
comprometeria a validade do teste: as tres sementes de uma mesma base nao sao
observacoes independentes do desempenho do metodo naquele dominio.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Valores criticos do teste de Nemenyi: q_alpha para k tratamentos, df = inf,
# ja divididos por sqrt(2) conforme a formulacao de Demsar (2006).
NEMENYI_Q = {
    0.05: {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
           8: 3.031, 9: 3.102, 10: 3.164},
    0.10: {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693,
           8: 2.780, 9: 2.855, 10: 2.920},
}

METHOD_ORDER = [
    "default", "grid_search", "random_search", "sequential_fs_hpo",
    "random_search_joint", "tpe", "tpe_joint", "ga_pso",
]


# --------------------------------------------------------------------------
# Leitura
# --------------------------------------------------------------------------

def evaluations_to_95pct(history: list[dict]) -> int | None:
    """Avaliacoes ate o metodo atingir 95% do MELHOR FITNESS QUE ELE PROPRIO
    alcancou na execucao.

    E uma metrica de eficiencia de convergencia sob orcamento fixo, nao de
    qualidade: um metodo ruim que converge cedo para seu proprio teto ruim
    pontua bem aqui. Ela so faz sentido lida ao lado da tabela de desempenho.

    Devolve None quando o melhor fitness nao e positivo: 95% de um valor
    negativo inverteria o sentido do limiar.
    """
    if not history:
        return None
    curva = [registro["best_so_far"] for registro in history]
    melhor = max(curva)
    if melhor <= 0:
        return None
    limiar = 0.95 * melhor
    for registro in history:
        if registro["best_so_far"] >= limiar:
            return int(registro["evaluation"])
    return None


def load_results(results_dir: Path) -> pd.DataFrame:
    """Uma linha por execucao (base x metodo x semente). Dados BRUTOS."""
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            print(f"  aviso: {path.name} nao e JSON valido, ignorado", file=sys.stderr)
            continue

        dataset = data["dataset"]
        holdout = data["holdout"]
        budget = data["budget"]
        rows.append(
            {
                "file": path.name,
                "dataset": dataset["name"] if isinstance(dataset, dict) else str(dataset),
                "method": data["optimizer"],
                "model_mode": data["model"],
                "seed": data["seed"],
                "budget": budget["max_evaluations"],
                "objective_evaluations": budget["used"],
                "cache_hits": budget["cache_hits"],
                "cache_hit_rate": budget.get("cache_hit_rate"),
                "best_fitness": holdout["cv_fitness"],
                "best_model": holdout["selected_model"],
                "n_features": holdout["n_features_selected"],
                "n_features_total": holdout["n_features_total"],
                "balanced_accuracy": holdout["metrics"]["balanced_accuracy"],
                "f1_macro": holdout["metrics"].get("f1_macro"),
                "roc_auc": holdout["metrics"].get("roc_auc"),
                "runtime": data["elapsed_seconds"],
                "eff95": evaluations_to_95pct(data.get("history", [])),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Agregacao e tabela de ablacao
# --------------------------------------------------------------------------

def aggregate(raw: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Matriz base x metodo, com as sementes agregadas pela media."""
    table = raw.pivot_table(
        index="dataset", columns="method", values=metric, aggfunc="mean"
    )
    ordered = [m for m in METHOD_ORDER if m in table.columns]
    extras = [m for m in table.columns if m not in METHOD_ORDER]
    return table[ordered + extras]


def ablation_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Tabela de ablacao: media +- desvio das sementes, por base e metodo."""
    metricas = ["balanced_accuracy", "best_fitness", "n_features",
                "runtime", "objective_evaluations", "eff95"]
    agrupado = raw.groupby(["dataset", "method"])[metricas].agg(["mean", "std"])
    agrupado.columns = [f"{m}_{s}" for m, s in agrupado.columns]
    return agrupado.reset_index()


# --------------------------------------------------------------------------
# Testes estatisticos
# --------------------------------------------------------------------------

def friedman(table: pd.DataFrame) -> dict:
    """Friedman com bloco = base. Exige a matriz JA agregada por semente."""
    completa = table.dropna(axis=0, how="any")
    n_blocos, k = completa.shape
    resultado = {
        "n_blocos": int(n_blocos),
        "k_metodos": int(k),
        "metodos": list(completa.columns),
        "bases_usadas": list(completa.index),
        "bases_descartadas": [b for b in table.index if b not in completa.index],
    }
    if n_blocos < 2 or k < 3:
        resultado["aplicavel"] = False
        resultado["motivo"] = (
            f"Friedman exige >= 3 tratamentos e >= 2 blocos; "
            f"ha {k} metodos e {n_blocos} bases completas"
        )
        return resultado

    stat, p = stats.friedmanchisquare(*[completa[c].to_numpy() for c in completa])
    # rank 1 = melhor (maior metrica), por isso o sinal invertido
    ranks = completa.rank(axis=1, ascending=False)
    resultado.update(
        {
            "aplicavel": True,
            "statistic": float(stat),
            "p_value": float(p),
            "mean_ranks": ranks.mean().to_dict(),
        }
    )
    return resultado


def critical_difference(k: int, n: int, alpha: float = 0.05) -> float | None:
    q = NEMENYI_Q.get(alpha, {}).get(k)
    if q is None:
        return None
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def nemenyi(friedman_result: dict, alpha: float = 0.05) -> dict:
    """Pos-hoc de Nemenyi: dois metodos diferem se |rank_i - rank_j| > CD."""
    if not friedman_result.get("aplicavel"):
        return {"aplicavel": False, "motivo": friedman_result.get("motivo")}

    ranks = friedman_result["mean_ranks"]
    k, n = friedman_result["k_metodos"], friedman_result["n_blocos"]
    cd = critical_difference(k, n, alpha)
    if cd is None:
        return {"aplicavel": False,
                "motivo": f"sem valor critico tabelado para k={k}, alpha={alpha}"}

    pares = []
    for a, b in combinations(ranks, 2):
        diff = abs(ranks[a] - ranks[b])
        pares.append(
            {"a": a, "b": b, "rank_a": round(ranks[a], 3), "rank_b": round(ranks[b], 3),
             "diff": round(diff, 3), "significativo": bool(diff > cd)}
        )
    return {"aplicavel": True, "alpha": alpha, "critical_difference": round(cd, 4),
            "mean_ranks": {m: round(r, 3) for m, r in ranks.items()},
            "comparacoes": sorted(pares, key=lambda p: -p["diff"])}


def holm(p_values: dict[tuple[str, str], float], alpha: float = 0.05) -> list[dict]:
    """Correcao de Holm-Bonferroni: ordena os p crescentes e compara com
    alpha/(m - i). Para na primeira nao rejeicao."""
    ordenado = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordenado)
    saida, ainda_rejeita = [], True
    for i, ((a, b), p) in enumerate(ordenado):
        limiar = alpha / (m - i)
        if p > limiar:
            ainda_rejeita = False
        saida.append(
            {"a": a, "b": b, "p_value": float(p), "limiar_holm": float(limiar),
             "significativo": bool(ainda_rejeita and p <= limiar)}
        )
    return saida


def wilcoxon_holm(table: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Wilcoxon pareado entre todos os pares, com correcao de Holm.

    Complementa o Nemenyi, nao o substitui. Motivo (Benavoli, Corani e
    Mangili, 2016): pos-hoc baseado em ranks medios produz conclusoes que
    dependem do CONJUNTO de metodos incluido na comparacao; o Wilcoxon
    pareado compara dois metodos usando apenas os dados desses dois.
    """
    completa = table.dropna(axis=0, how="any")
    if len(completa) < 3:
        return {"aplicavel": False,
                "motivo": f"apenas {len(completa)} bases completas; "
                          f"Wilcoxon pareado precisa de mais blocos"}

    brutos, ignorados = {}, []
    for a, b in combinations(completa.columns, 2):
        x, y = completa[a].to_numpy(), completa[b].to_numpy()
        if np.allclose(x, y):
            ignorados.append({"a": a, "b": b, "motivo": "series identicas"})
            continue
        try:
            _, p = stats.wilcoxon(x, y)
        except ValueError as exc:
            ignorados.append({"a": a, "b": b, "motivo": str(exc)})
            continue
        brutos[(a, b)] = p

    if not brutos:
        return {"aplicavel": False, "motivo": "nenhum par comparavel",
                "ignorados": ignorados}
    return {"aplicavel": True, "alpha": alpha, "n_blocos": int(len(completa)),
            "comparacoes": holm(brutos, alpha), "ignorados": ignorados}


# --------------------------------------------------------------------------
# Graficos
# --------------------------------------------------------------------------

def plot_convergence(results_dir: Path, out_dir: Path) -> list[Path]:
    """Curvas de convergencia: x = avaliacoes acumuladas, y = melhor fitness.

    O eixo x e avaliacoes, nunca geracao ou iteracao: Grid Search e Random
    Search nao tem estrutura geracional e nao poderiam ser representados no
    mesmo grafico sob outra escala.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    por_base: dict[str, dict[str, list]] = {}
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text())
        history = data.get("history") or []
        if not history:
            continue
        base = data["dataset"]["name"] if isinstance(data["dataset"], dict) else data["dataset"]
        por_base.setdefault(base, {}).setdefault(data["optimizer"], []).append(
            (
                np.array([r["evaluation"] for r in history]),
                np.array([r["best_so_far"] for r in history]),
            )
        )

    gerados = []
    for base, metodos in por_base.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        # Grid COMUM a todos os metodos da base. Metodos que consomem menos
        # avaliacoes que os demais (o 'default' gasta uma unica) sao estendidos
        # segurando o ultimo valor: e o que "melhor fitness ate o momento"
        # significa depois que o metodo parou. Sem isso o 'default' viraria um
        # ponto invisivel com entrada na legenda, e a curva mentiria por omissao.
        maximo = max(int(x.max()) for exs in metodos.values() for x, _ in exs)
        grid = np.arange(1, maximo + 1)
        for metodo in [m for m in METHOD_ORDER if m in metodos] + \
                      [m for m in metodos if m not in METHOD_ORDER]:
            execucoes = metodos[metodo]
            # np.interp segura o ultimo valor fora do dominio, que e o
            # comportamento correto para uma curva de melhor-ate-agora
            curvas = [np.interp(grid, x, y) for x, y in execucoes]
            estilo = {"ls": "--", "lw": 1.2} if len(execucoes[0][0]) == 1 else {}
            ax.step(grid, np.mean(curvas, axis=0), where="post", label=metodo,
                    **estilo)
        ax.set_xlabel("avaliacoes acumuladas da funcao objetivo")
        ax.set_ylabel("melhor fitness (CV) ate o momento")
        ax.set_title(f"Convergencia — {base}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        destino = out_dir / f"convergencia_{base}.png"
        fig.tight_layout()
        fig.savefig(destino, dpi=150)
        plt.close(fig)
        gerados.append(destino)
    return gerados


def plot_cd_diagram(nemenyi_result: dict, out_path: Path) -> Path | None:
    """Diagrama de Critical Difference (Demsar, 2006), em matplotlib puro.

    Nao vale acrescentar dependencia so para isto: o diagrama e uma linha de
    ranks com barras ligando os grupos que NAO diferem significativamente.
    """
    if not nemenyi_result.get("aplicavel"):
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks = nemenyi_result["mean_ranks"]
    cd = nemenyi_result["critical_difference"]
    ordenado = sorted(ranks.items(), key=lambda kv: kv[1])
    nomes = [n for n, _ in ordenado]
    valores = [v for _, v in ordenado]

    esquerda, direita = min(valores) - 0.5, max(valores) + 0.5
    passo = 0.55
    eixo_y = 0.0
    y_min = eixo_y - 1.0 - (len(nomes) - 1) * passo

    fig, ax = plt.subplots(figsize=(9, 1.9 + 0.34 * len(nomes)))
    ax.set_xlim(esquerda - (max(valores) - min(valores)) * 0.55 - 0.4, direita + 0.15)
    ax.set_ylim(y_min - 0.45, eixo_y + 1.35)
    ax.axis("off")

    # eixo de ranks
    ax.hlines(eixo_y, esquerda, direita, color="black")
    for tick in np.arange(np.floor(min(valores)), np.ceil(max(valores)) + 0.5, 0.5):
        if not esquerda <= tick <= direita:
            continue
        ax.vlines(tick, eixo_y, eixo_y + 0.10, color="black")
        ax.text(tick, eixo_y + 0.17, f"{tick:g}", ha="center", fontsize=8)

    # barra de CD, acima dos rotulos do eixo. Ela pode ser MAIS LARGA que o
    # intervalo de ranks: isso nao e erro de desenho, significa que nenhum par
    # de metodos difere significativamente.
    ax.hlines(eixo_y + 0.95, esquerda, esquerda + cd, color="black", lw=3)
    ax.vlines([esquerda, esquerda + cd], eixo_y + 0.88, eixo_y + 1.02,
              color="black", lw=1.5)
    ax.text(esquerda + cd / 2, eixo_y + 1.10, f"CD = {cd:.3f}",
            ha="center", fontsize=9)

    # conectores metodo -> posicao no eixo
    for i, (nome, valor) in enumerate(ordenado):
        y = eixo_y - 1.0 - i * passo
        ax.hlines(y, esquerda, valor, color="gray", lw=0.8)
        ax.vlines(valor, y, eixo_y, color="gray", lw=0.8)
        ax.text(esquerda - 0.05, y, f"{nome} ({valor:.2f})",
                ha="right", va="center", fontsize=9)

    # grupos que NAO diferem significativamente (barras horizontais grossas)
    grupos = []
    for i in range(len(ordenado)):
        j = i
        while j + 1 < len(ordenado) and valores[j + 1] - valores[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in grupos):
            grupos.append((i, j))
    for n, (i, j) in enumerate(grupos):
        ax.hlines(eixo_y - 0.30 - n * 0.16, valores[i] - 0.02, valores[j] + 0.02,
                  color="black", lw=2.5)

    ax.set_title("Diagrama de Critical Difference (Nemenyi)", fontsize=10, y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def add_parser(subparsers) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "analyze",
        help="testes estatisticos, tabelas e figuras a partir dos JSON",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", default="results",
                        help="pasta com os JSON das execucoes")
    parser.add_argument("--out-dir", default="analysis",
                        help="onde gravar tabelas e figuras")
    parser.add_argument("--metric", default="balanced_accuracy",
                        help="metrica do diagrama de CD (balanced_accuracy, "
                             "best_fitness, eff95)")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--no-plots", action="store_true")
    parser.set_defaults(_execute=execute)
    return parser


def execute(args) -> int:
    results_dir, out_dir = Path(args.results_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_results(results_dir)
    if raw.empty:
        print(f"nenhum resultado em {results_dir}. Rode `evoforest run` ou "
              f"`evoforest benchmark` antes de analisar.", file=sys.stderr)
        return 1

    raw.to_csv(out_dir / "execucoes_brutas.csv", index=False)

    orcamentos = sorted(int(b) for b in raw["budget"].unique())
    if len(orcamentos) > 1:
        print(f"AVISO: orcamentos diferentes no mesmo conjunto {orcamentos}. "
              f"A comparacao entre metodos pressupoe orcamento IGUAL para "
              f"todos; separe as execucoes por orcamento antes de concluir "
              f"qualquer coisa.\n", file=sys.stderr)
    print(f"{len(raw)} execucoes | {raw['dataset'].nunique()} bases | "
          f"{raw['method'].nunique()} metodos | sementes: "
          f"{sorted(int(s) for s in raw['seed'].unique())}\n")

    ablacao = ablation_report(raw)
    ablacao.to_csv(out_dir / "ablacao.csv", index=False)

    resumo = {}
    for metric in ["balanced_accuracy", "best_fitness", "eff95"]:
        table = aggregate(raw, metric)
        table.to_csv(out_dir / f"matriz_{metric}.csv")
        # eff95: MENOS avaliacoes e melhor, entao o rank inverte
        para_teste = -table if metric == "eff95" else table
        fried = friedman(para_teste)
        resumo[metric] = {
            "friedman": fried,
            "nemenyi": nemenyi(fried, args.alpha),
            "wilcoxon_holm": wilcoxon_holm(para_teste, args.alpha),
        }

        print(f"=== {metric} ===")
        if not fried.get("aplicavel"):
            print(f"  Friedman nao aplicavel: {fried.get('motivo')}\n")
            continue
        print(f"  Friedman: chi2={fried['statistic']:.4f}  p={fried['p_value']:.5f}  "
              f"(N={fried['n_blocos']} bases, k={fried['k_metodos']} metodos)")
        ranks = sorted(fried["mean_ranks"].items(), key=lambda kv: kv[1])
        print("  ranks medios (1 = melhor): " +
              ", ".join(f"{n}={v:.2f}" for n, v in ranks))
        nem = resumo[metric]["nemenyi"]
        if nem.get("aplicavel"):
            print(f"  Nemenyi CD(alpha={args.alpha}) = {nem['critical_difference']}")
            sig = [c for c in nem["comparacoes"] if c["significativo"]]
            print(f"  pares significativos (Nemenyi): {len(sig)}")
        wil = resumo[metric]["wilcoxon_holm"]
        if wil.get("aplicavel"):
            sig = [c for c in wil["comparacoes"] if c["significativo"]]
            print(f"  pares significativos (Wilcoxon-Holm): {len(sig)}")
            for c in sig:
                print(f"    {c['a']} vs {c['b']}: p={c['p_value']:.5f}")
        else:
            print(f"  Wilcoxon-Holm nao aplicavel: {wil.get('motivo')}")
        print()

    (out_dir / "estatistica.json").write_text(json.dumps(resumo, indent=2, default=str))

    if not args.no_plots:
        curvas = plot_convergence(results_dir, out_dir)
        print(f"curvas de convergencia: {len(curvas)} arquivo(s)")
        principal = resumo[args.metric]["nemenyi"]
        cd_path = plot_cd_diagram(principal, out_dir / f"cd_{args.metric}.png")
        print(f"diagrama de CD: {cd_path if cd_path else 'nao aplicavel'}")

    print(f"\nsaida em {out_dir}")
    return 0
