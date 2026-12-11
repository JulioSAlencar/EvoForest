"""Rebuild every table and statistic of the JBCS manuscript from result JSONs.

Usage:
    python paper/scripts/jbcs_tables.py RESULTS_DIR OUT_DIR

Reads RESULTS_DIR/<dataset>__cash__<method>__seed<k>.json, averages the seeds
within each dataset (one block per dataset, as in Demsar 2006) and writes:

    OUT_DIR/summary.json     every number quoted in the paper
    OUT_DIR/tab_*.tex        LaTeX table bodies included by main.tex

Methods without results are simply absent: the six-method analysis of the
original experiment is reproduced when only those 180 files are present, and
the TPE rows/columns appear once tpe / tpe_joint results are added.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

CORE = ["default", "grid_search", "random_search", "sequential_fs_hpo",
        "random_search_joint", "ga_pso"]
TPE = ["tpe", "tpe_joint"]
LABEL = {"default": "Default", "grid_search": "Grid", "random_search": "RS",
         "sequential_fs_hpo": "Seq.", "random_search_joint": "\\rsj{}",
         "ga_pso": "GA-PSO", "tpe": "TPE", "tpe_joint": "\\tpej{}"}
DATASETS = ["adult", "blood-transfusion-service-center", "breast_cancer",
            "climate-model-simulation-crashes", "credit-card-fraud", "credit-g",
            "kc1", "phoneme", "qsar-biodeg", "spambase"]
DLABEL = {"adult": "Adult", "blood-transfusion-service-center": "blood-transf.",
          "breast_cancer": "breast\\_cancer",
          "climate-model-simulation-crashes": "climate-crashes",
          "credit-card-fraud": "credit-card-fraud", "credit-g": "credit-g",
          "kc1": "kc1", "phoneme": "phoneme", "qsar-biodeg": "qsar-biodeg",
          "spambase": "spambase"}
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102, 10: 3.164}

# Pre-specified factor contrasts (first minus second). Joint = feature mask
# searched jointly with algorithm and hyperparameters; adaptive = search uses
# past evaluations.
CONTRASTS = [
    ("random_search_joint", "random_search", "joint", "random"),
    ("tpe_joint", "tpe", "joint", "TPE"),
    ("tpe", "random_search", "adaptive", "non-joint"),
    ("tpe_joint", "random_search_joint", "adaptive", "joint, TPE"),
    ("ga_pso", "random_search_joint", "adaptive", "joint, GA-PSO"),
    ("ga_pso", "tpe_joint", "engine", "joint, adaptive"),
]


def load(results_dir: Path):
    runs = defaultdict(list)  # (dataset, method) -> list of run dicts
    for f in sorted(results_dir.glob("*__cash__*__seed*.json")):
        d = json.loads(f.read_text())
        name, _, method, _ = f.stem.split("__")
        h = d["holdout"]
        n_sel, n_tot = h["n_features_selected"], h["n_features_total"]
        fit = h["cv_fitness"]
        cv_unpen = fit + d["alpha"] * n_sel / n_tot
        runs[(name, method)].append({
            "seed": d["seed"], "fitness": fit, "cv_ba": cv_unpen,
            "test_ba": h["metrics"]["balanced_accuracy"],
            "f1": h["metrics"].get("f1_macro"),
            "precision": h["metrics"].get("precision_macro"),
            "auc": h["metrics"].get("roc_auc"),
            "optimism": cv_unpen - h["metrics"]["balanced_accuracy"],
            "time": d["elapsed_seconds"], "used": d["budget"]["used"],
            "cache_hits": d["budget"].get("cache_hits", 0),
            "frac_features": n_sel / n_tot, "model": h["selected_model"],
        })
    return runs


def matrix(runs, methods, key, agg=np.mean):
    return np.array([[agg([r[key] for r in runs[(ds, m)]]) for m in methods]
                     for ds in DATASETS])


def friedman(X, higher_is_better=True):
    N, L = X.shape
    R = np.array([stats.rankdata(-x if higher_is_better else x) for x in X])
    avg = R.mean(0)
    chi2, p = stats.friedmanchisquare(*X.T)
    ff = (N - 1) * chi2 / (N * (L - 1) - chi2)
    p_ff = stats.f.sf(ff, L - 1, (L - 1) * (N - 1))
    cd = NEMENYI_Q05[L] * np.sqrt(L * (L + 1) / (6 * N))
    return avg, chi2, p, ff, p_ff, cd


def wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    if np.all(d == 0):
        return wins, losses, 1.0, 0.0
    p = stats.wilcoxon(a, b, method="exact" if np.all(d != 0) else "auto").pvalue
    return wins, losses, float(p), float(d.mean())


def holm(pvals, alpha=0.05):
    order = np.argsort(pvals)
    m = len(pvals)
    reject = [False] * m
    for step, i in enumerate(order):
        if pvals[i] <= alpha / (m - step):
            reject[i] = True
        else:
            break
    return reject


def nemenyi_cliques(avg, methods, cd):
    order = np.argsort(avg)
    r = avg[order]
    cliques = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    return [(methods[order[a]], methods[order[b]]) for a, b in cliques]


def fmt(x, nd=4):
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("0.") else s.replace("-0.", "$-$.")


def per_dataset_table(X, methods, avg, higher=True, nd=4):
    lines = []
    for i, ds in enumerate(DATASETS):
        best = X[i].max() if higher else X[i].min()
        cells = [("\\textbf{%s}" if np.isclose(v, best, atol=5e-5) else "%s") % fmt(v, nd)
                 for v in X[i]]
        lines.append(DLABEL[ds] + " & " + " & ".join(cells) + "\\\\")
    lines.append("\\midrule")
    b = avg.min()
    lines.append("Avg.\\ rank & " + " & ".join(
        ("\\textbf{%.2f}" if np.isclose(a, b) else "%.2f") % a for a in avg) + "\\\\")
    return "\n".join(lines)


def main(results_dir: str, out_dir: str) -> None:
    runs = load(Path(results_dir))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    present = {m for (_, m) in runs}
    complete = [m for m in CORE + TPE
                if m in present and all(len(runs[(ds, m)]) > 0 for ds in DATASETS)]
    summary = {"methods": complete, "n_runs": {m: sum(len(runs[(ds, m)]) for ds in DATASETS)
                                              for m in complete}}

    measures = {"fitness": True, "cv_ba": True, "test_ba": True, "time": False}
    for name, higher in measures.items():
        X = matrix(runs, complete, name)
        avg, chi2, p, ff, pff, cd = friedman(X, higher)
        summary[name] = {
            "per_dataset": {ds: dict(zip(complete, map(float, X[i])))
                            for i, ds in enumerate(DATASETS)},
            "avg_rank": dict(zip(complete, map(float, avg))),
            "friedman_chi2": float(chi2), "friedman_p": float(p),
            "iman_davenport_F": float(ff), "iman_davenport_p": float(pff),
            "nemenyi_cd": float(cd),
            "nemenyi_cliques": nemenyi_cliques(avg, complete, cd),
        }
        # GA-PSO as control (family = all other methods)
        if "ga_pso" in complete:
            others = [m for m in complete if m != "ga_pso"]
            g = complete.index("ga_pso")
            res = []
            for m in others:
                j = complete.index(m)
                a, b = (X[:, g], X[:, j]) if higher else (-X[:, g], -X[:, j])
                res.append((m,) + wilcoxon(a, b))
            rej = holm([r[3] for r in res])
            summary[name]["vs_ga_pso"] = [
                {"method": r[0], "wins": r[1], "losses": r[2], "p": r[3],
                 "mean_diff": r[4], "holm_significant": bool(s)}
                for r, s in zip(res, rej)]
        if name in ("fitness", "test_ba"):
            (out / f"tab_{name}_rows.tex").write_text(
                per_dataset_table(X, complete, avg, higher))

    # factor contrasts, Holm within each measure over the available contrasts
    summary["contrasts"] = {}
    for name in ("fitness", "cv_ba", "test_ba", "optimism"):
        X = matrix(runs, complete, name)
        rows = []
        for a, b, factor, held in CONTRASTS:
            if a in complete and b in complete:
                w, l, p, md = wilcoxon(X[:, complete.index(a)], X[:, complete.index(b)])
                rows.append({"a": a, "b": b, "factor": factor, "held_fixed": held,
                             "wins": w, "losses": l, "p": p, "mean_diff": md})
        for r, s in zip(rows, holm([r["p"] for r in rows])):
            r["holm_significant"] = bool(s)
        summary["contrasts"][name] = rows

    # optimism, time, budget, final algorithm
    opt = {}
    hard = {"climate-model-simulation-crashes", "credit-card-fraud"}
    for m in complete:
        allr = [r for ds in DATASETS for r in runs[(ds, m)]]
        o = np.array([r["optimism"] for r in allr])
        o8 = [r["optimism"] for ds in DATASETS if ds not in hard for r in runs[(ds, m)]]
        opt[m] = {"mean": float(o.mean()), "sd": float(o.std(ddof=1)),
                  "median": float(np.median(o)), "mean_8": float(np.mean(o8)),
                  "time_total_h": float(sum(r["time"] for r in allr) / 3600),
                  "time_median_s": float(np.median([r["time"] for r in allr])),
                  "used_mean": float(np.mean([r["used"] for r in allr])),
                  "frac_features": float(np.mean([r["frac_features"] for r in allr])),
                  "used_min": int(min(r["used"] for r in allr)),
                  "used_max": int(max(r["used"] for r in allr)),
                  "cache_hits_mean": float(np.mean([r["cache_hits"] for r in allr])),
                  "final_models": {k: sum(r["model"] == k for r in allr)
                                   for k in ("random_forest", "xgboost", "lightgbm")}}
    summary["per_method"] = opt
    cvm, tem = matrix(runs, complete, "cv_ba"), matrix(runs, complete, "test_ba")
    summary["optimism_median_ds"] = dict(zip(complete, map(float, np.median(cvm - tem, axis=0))))

    # complementary metrics and seed SDs (per dataset)
    for key in ("auc", "f1", "precision"):
        summary[key] = {ds: dict(zip(complete, map(float, row)))
                        for ds, row in zip(DATASETS, matrix(runs, complete, key))}
    for key in ("fitness", "test_ba"):
        sd = matrix(runs, complete, key, agg=lambda v: np.std(v, ddof=1))
        summary[f"sd_{key}"] = {ds: dict(zip(complete, map(float, row)))
                                for ds, row in zip(DATASETS, sd)}

    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_latex(summary, out)
    print("methods:", ", ".join(complete))
    for name in measures:
        s = summary[name]
        print(f"{name:8s} ranks", {LABEL[k]: round(v, 2) for k, v in s["avg_rank"].items()},
              f"chi2={s['friedman_chi2']:.2f} FF={s['iman_davenport_F']:.2f} CD={s['nemenyi_cd']:.2f}")
    for name, rows in summary["contrasts"].items():
        for r in rows:
            print(f"  [{name}] {LABEL[r['a']]} vs {LABEL[r['b']]} ({r['factor']}): "
                  f"{r['wins']}-{r['losses']} p={r['p']:.3f} d={r['mean_diff']:+.4f}"
                  f"{' *' if r['holm_significant'] else ''}")
    for m, v in opt.items():
        print(f"  {LABEL[m]:8s} optimism {v['mean']:+.3f} (sd {v['sd']:.3f}, med {v['median']:+.3f},"
              f" 8ds {v['mean_8']:+.3f})  time {v['time_total_h']:.2f} h")


def _rows(table, methods, nd=4, best="max"):
    lines = []
    for ds in DATASETS:
        vals = [table[ds][m] for m in methods]
        target = max(vals) if best == "max" else (min(vals) if best == "min" else None)
        cells = []
        for v in vals:
            txt = fmt(v, nd)
            if target is not None and abs(v - target) < 5e-5:
                txt = "\\textbf{%s}" % txt
            cells.append(txt)
        lines.append(DLABEL[ds] + " & " + " & ".join(cells) + "\\\\")
    return lines


def _rank_row(avg, methods):
    b = min(avg[m] for m in methods)
    return "Avg.\\ rank & " + " & ".join(
        ("\\textbf{%.2f}" if abs(avg[m] - b) < 1e-9 else "%.2f") % avg[m] for m in methods) + "\\\\"


def _signed(x, nd=4):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.{nd}f}"


def _cd_tikz(avg, cliques, cd, methods):
    """TikZ body of a Demsar critical-difference diagram (ranks 1..L)."""
    L = len(methods)
    x0, w = 1.95, 4.5
    X = lambda r: x0 + w * (r - 1) / (L - 1)  # noqa: E731
    out = [f"\\draw[thick] ({X(1):.3f},0) -- ({X(L):.3f},0);"]
    for r in range(1, L + 1):
        out.append(f"\\draw ({X(r):.3f},0) -- ++(0,0.12) node[above,font=\\scriptsize]{{{r}}};")
    out.append(f"\\draw[very thick,|-|] ({X(1):.3f},0.85) -- ({X(1 + cd):.3f},0.85) "
               f"node[midway,above,font=\\scriptsize]{{CD = {cd:.2f}}};")
    order = sorted(methods, key=lambda m: avg[m])
    half = (L + 1) // 2
    left, right = order[:half], order[half:][::-1]
    for k, m in enumerate(left, 1):
        out.append(f"\\draw[gray] ({X(avg[m]):.3f},0) |- ({x0 - 0.2:.2f},{-0.55 - 0.36 * k:.3f}) "
                   f"node[left,font=\\scriptsize,text=black]{{{LABEL[m]} ({avg[m]:.2f})}};")
    for k, m in enumerate(right, 1):
        out.append(f"\\draw[gray] ({X(avg[m]):.3f},0) |- ({x0 + w + 0.2:.2f},{-0.55 - 0.36 * k:.3f}) "
                   f"node[right,font=\\scriptsize,text=black]{{{LABEL[m]} ({avg[m]:.2f})}};")
    for lvl, (a, b) in enumerate(cliques):
        out.append(f"\\draw[line width=1.5pt] ({X(avg[a]) - 0.04:.3f},{-0.13 - 0.12 * lvl:.3f}) -- "
                   f"({X(avg[b]) + 0.04:.3f},{-0.13 - 0.12 * lvl:.3f});")
    return "\n".join(out)


def write_latex(summary, out):
    methods = summary["methods"]
    head = "Dataset & " + " & ".join(LABEL[m] for m in methods) + "\\\\"
    (out / "tab_head.tex").write_text(head)
    (out / "tab_colspec.tex").write_text("@{}l" + "r" * len(methods) + "@{}")
    for key, best in (("fitness", "max"), ("test_ba", "max")):
        s = summary[key]
        lines = _rows(s["per_dataset"], methods, best=best)
        lines += ["\\midrule", _rank_row(s["avg_rank"], methods)]
        (out / f"tab_{key}.tex").write_text("\n".join(lines))
    for key in ("sd_fitness", "sd_test_ba", "f1", "precision", "auc"):
        best = "max" if key in ("f1", "precision", "auc") else None
        (out / f"tab_{key}.tex").write_text("\n".join(_rows(summary[key], methods, best=best)))
    for key in ("fitness", "test_ba", "time"):
        s = summary[key]
        (out / f"cd_{key}.tex").write_text(
            _cd_tikz(s["avg_rank"], s["nemenyi_cliques"], s["nemenyi_cd"], methods))
    pm = summary["per_method"]
    rows = []
    for m in methods:
        v = pm[m]
        rows.append(f"{LABEL[m]} & {_signed(v['mean'], 3)} & {v['sd']:.3f} & "
                    f"{_signed(summary['optimism_median_ds'][m], 3)} & {_signed(v['mean_8'], 3)}\\\\")
    (out / "tab_optimism.tex").write_text("\n".join(rows))
    rows = []
    for m in methods:
        v = pm[m]
        rows.append(f"{LABEL[m]} & {v['time_total_h']:.2f} & {v['time_median_s']:.0f} & "
                    f"{summary['time']['avg_rank'][m]:.2f}\\\\")
    (out / "tab_time.tex").write_text("\n".join(rows))
    rows = []
    for m in methods:
        v = pm[m]
        used = f"{v['used_mean']:.1f}" if v["used_min"] != v["used_max"] else f"{v['used_mean']:.0f}"
        rows.append(f"{LABEL[m]} & {used} & {v['used_min']} & {v['used_max']} & {v['cache_hits_mean']:.1f}\\\\")
    (out / "tab_budget.tex").write_text("\n".join(rows))
    rows = []
    names = {"joint": "joint", "adaptive": "adaptive", "engine": "engine"}
    for i, base in enumerate(summary["contrasts"]["fitness"]):
        cells = []
        for meas in ("fitness", "cv_ba", "test_ba", "optimism"):
            r = summary["contrasts"][meas][i]
            star = "$^{*}$" if r["holm_significant"] else ""
            cells.append(f"{r['wins']}--{r['losses']}, {r['p']:.3f}{star}, {_signed(r['mean_diff'])}")
        rows.append(f"{LABEL[base['a']]} vs.\\ {LABEL[base['b']]} & {names[base['factor']]} "
                    f"({base['held_fixed']}) & " + " & ".join(cells) + "\\\\")
    (out / "tab_contrasts.tex").write_text("\n".join(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
