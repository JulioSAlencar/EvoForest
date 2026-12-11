"""Resumo legivel dos resultados: `resumo.html` + `resumo.csv`.

Le os JSON gravados por `evoforest run` (um por execucao) e responde, sem
precisar abrir arquivo por arquivo:

  - qual algoritmo cada execucao escolheu, com que hiperparametros e com que
    variaveis;
  - como os metodos se comparam em cada base (media das sementes);
  - quais variaveis aparecem com mais frequencia entre as sementes;
  - qual execucao serve de referencia em cada base.

Nao treina nada e nao depende de scipy/matplotlib: roda em segundos sobre
qualquer pasta de resultados, seja uma execucao isolada de `--optimizer
ga_pso`, uma de `--model random_forest`, ou o lote completo do benchmark.

A execucao de referencia de cada base e a de MAIOR FITNESS EM CV -- o criterio
que a propria busca otimiza. Escolher pela metrica do holdout seria olhar o
conjunto de teste para decidir, e o numero reportado deixaria de ser uma
estimativa honesta.
"""

from __future__ import annotations

import csv
import html
import json
import logging
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

log = logging.getLogger("evoforest.summary")

HTML_NAME = "resumo.html"
CSV_NAME = "resumo.csv"

# Ordem de exibicao: do mais simples ao metodo proposto. Metodos fora da lista
# (ou com --model fixo) vao para o fim, em ordem alfabetica.
METHOD_ORDER = [
    "default", "grid_search", "random_search", "sequential_fs_hpo",
    "random_search_joint", "tpe", "tpe_joint", "ga_pso",
]

ALGO_LABEL = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}


@dataclass
class Run:
    file: str
    dataset: str
    n_samples: int | None
    n_features_total: int
    n_classes: int | None
    method: str
    seed: int
    algorithm: str
    params: dict
    features: list[str]
    cv_fitness: float
    metrics: dict
    budget_used: int | None
    budget_max: int | None
    seconds: float | None
    extra: dict = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def balanced_accuracy(self) -> float:
        return self.metrics["balanced_accuracy"]


def method_label(optimizer: str, model: str) -> str:
    """`ga_pso` em modo CASH; `ga_pso [random_forest]` com algoritmo fixo."""
    return optimizer if model == "cash" else f"{optimizer} [{model}]"


def _method_key(method: str) -> tuple:
    base = method.split(" [")[0]
    pos = METHOD_ORDER.index(base) if base in METHOD_ORDER else len(METHOD_ORDER)
    return (pos, method)


def load_runs(results_dir: Path) -> list[Run]:
    """Uma entrada por JSON de execucao. Ignora (com aviso) o que nao for."""
    runs = []
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text())
            ds, ho = data["dataset"], data["holdout"]
            runs.append(Run(
                file=path.name,
                dataset=ds["name"] if isinstance(ds, dict) else str(ds),
                n_samples=ds.get("n_samples") if isinstance(ds, dict) else None,
                n_features_total=ho["n_features_total"],
                n_classes=ds.get("n_classes") if isinstance(ds, dict) else None,
                method=method_label(data["optimizer"], data.get("model", "cash")),
                seed=data["seed"],
                algorithm=ho["selected_model"],
                params=ho.get("best_params") or {},
                features=list(ho["selected_features"]),
                cv_fitness=ho["cv_fitness"],
                metrics=ho["metrics"],
                budget_used=data.get("budget", {}).get("used"),
                budget_max=data.get("budget", {}).get("max_evaluations"),
                seconds=data.get("elapsed_seconds"),
            ))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            log.warning("%s nao e um resultado de execucao (%s); ignorado",
                        path.name, exc)
    return runs


def reference_run(runs: list[Run]) -> Run:
    """Maior fitness em CV; empate -> menos variaveis -> menor semente."""
    return max(runs, key=lambda r: (r.cv_fitness, -r.n_features, -r.seed))


# --------------------------------------------------------------------------
# Formatacao
# --------------------------------------------------------------------------

def _num(v, casas: int = 4) -> str:
    return "—" if v is None else f"{v:.{casas}f}"


def _fmt_param(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def params_text(params: dict) -> str:
    return "; ".join(f"{k}={_fmt_param(v)}" for k, v in params.items())


def _algo(nome: str) -> str:
    return ALGO_LABEL.get(nome, nome)


def _mean_std(valores: list[float]) -> str:
    if not valores:
        return "—"
    m = statistics.fmean(valores)
    if len(valores) == 1:
        return f"{m:.4f}"
    return f"{m:.4f} ± {statistics.stdev(valores):.4f}"


# --------------------------------------------------------------------------
# CSV: uma linha por execucao, tudo o que importa, abre em qualquer planilha
# --------------------------------------------------------------------------

CSV_COLUMNS = [
    "base", "metodo", "semente", "algoritmo", "variaveis_usadas",
    "variaveis_total", "fitness_cv", "acuracia_balanceada", "f1_macro",
    "roc_auc", "avaliacoes", "tempo_s", "referencia_da_base",
    "hiperparametros", "variaveis", "arquivo",
]


def write_csv(runs: list[Run], path: Path) -> None:
    refs = {id(reference_run(rs)) for rs in _by_dataset(runs).values()}
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        for r in sorted(runs, key=lambda r: (r.dataset, _method_key(r.method), r.seed)):
            w.writerow([
                r.dataset, r.method, r.seed, r.algorithm, r.n_features,
                r.n_features_total, _num(r.cv_fitness), _num(r.balanced_accuracy),
                _num(r.metrics.get("f1_macro")), _num(r.metrics.get("roc_auc")),
                r.budget_used, r.seconds, "sim" if id(r) in refs else "",
                params_text(r.params), "; ".join(r.features), r.file,
            ])


# --------------------------------------------------------------------------
# HTML: pagina unica, sem JS nem dependencias externas
# --------------------------------------------------------------------------

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6b66;--line:#e4e3de;--card:#fff;
--accent:#2f6f4f;--accent-bg:#e6f1ea;--chip:#efeee9}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--muted:#9d9c95;
--line:#34332f;--card:#1f1f1d;--accent:#7cc79d;--accent-bg:#1f3328;--chip:#2b2a27}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:40px 0 8px}
h3{font-size:16px;margin:20px 0 6px}
p.sub,.muted{color:var(--muted)}p.sub{margin:0 0 24px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--line);
vertical-align:top;white-space:nowrap}
tr:last-child td{border-bottom:0}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);font-weight:600}
td.n,th.n{text-align:right}
td.wrap{white-space:normal;min-width:260px}
.best{background:var(--accent-bg);color:var(--accent);font-weight:600}
tr.ref td{background:var(--accent-bg)}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:99px;
background:var(--accent);color:var(--bg);margin-left:6px;vertical-align:1px}
.chip{display:inline-block;background:var(--chip);border-radius:4px;padding:0 6px;
margin:1px 2px;font-size:13px}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0 4px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:150px}
.kpi b{display:block;font-size:18px}.kpi span{font-size:12px;color:var(--muted)}
details{background:var(--card);border:1px solid var(--line);border-radius:8px;
margin:10px 0;padding:0 16px}
details[open]{padding-bottom:16px}
summary{cursor:pointer;padding:12px 0;font-weight:600}
summary .muted{font-weight:400}
.bar{display:inline-block;height:8px;background:var(--accent);border-radius:2px;vertical-align:middle}
code{font-size:13px}
"""


def _e(s) -> str:
    return html.escape(str(s))


def _table(head: list[tuple[str, str]], rows: list[str]) -> str:
    ths = "".join(f'<th class="{c}">{_e(t)}</th>' for t, c in head)
    return (f'<div class="scroll"><table><thead><tr>{ths}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _by_dataset(runs: list[Run]) -> dict[str, list[Run]]:
    grupos: dict[str, list[Run]] = defaultdict(list)
    for r in runs:
        grupos[r.dataset].append(r)
    return dict(sorted(grupos.items()))


def _mean_ranks(matriz: dict[str, dict[str, float]], metodos: list[str]) -> dict[str, float]:
    """Rank medio por base (1 = melhor, empates pela media), so nas bases em
    que todos os metodos rodaram -- senao os ranks nao sao comparaveis."""
    somas = defaultdict(float)
    n = 0
    for linha in matriz.values():
        if not all(m in linha for m in metodos):
            continue
        n += 1
        ordenado = sorted(metodos, key=lambda m: -linha[m])
        i = 0
        while i < len(ordenado):
            j = i
            while j + 1 < len(ordenado) and linha[ordenado[j + 1]] == linha[ordenado[i]]:
                j += 1
            rank = (i + j) / 2 + 1
            for m in ordenado[i:j + 1]:
                somas[m] += rank
            i = j + 1
    return {m: somas[m] / n for m in metodos} if n else {}


def _overview(grupos: dict[str, list[Run]], metodos: list[str]) -> str:
    matriz: dict[str, dict[str, float]] = {}
    rows = []
    for base, runs in grupos.items():
        linha = {}
        for m in metodos:
            vals = [r.balanced_accuracy for r in runs if r.method == m]
            if vals:
                linha[m] = statistics.fmean(vals)
        matriz[base] = linha
        melhor = max(linha.values())
        cels = "".join(
            f'<td class="n{" best" if linha.get(m) == melhor and len(linha) > 1 else ""}">'
            f'{_num(linha.get(m))}</td>' for m in metodos)
        rows.append(f"<tr><td>{_e(base)}</td>{cels}</tr>")

    if len(metodos) > 1:
        ranks = _mean_ranks(matriz, metodos)
        if ranks:
            melhor = min(ranks.values())
            cels = "".join(
                f'<td class="n{" best" if ranks[m] == melhor else ""}">{ranks[m]:.2f}</td>'
                for m in metodos)
            rows.append(f'<tr><td><b>rank médio</b> <span class="muted">(1 = melhor)</span>'
                        f"</td>{cels}</tr>")
    head = [("base", "")] + [(m, "n") for m in metodos]
    return _table(head, rows)


def _references(grupos: dict[str, list[Run]]) -> str:
    rows = []
    for base, runs in grupos.items():
        r = reference_run(runs)
        rows.append(
            f"<tr><td>{_e(base)}</td><td>{_e(r.method)}</td><td class='n'>{r.seed}</td>"
            f"<td><b>{_e(_algo(r.algorithm))}</b></td>"
            f"<td class='n'>{r.n_features}/{r.n_features_total}</td>"
            f"<td class='n'>{_num(r.cv_fitness)}</td>"
            f"<td class='n'>{_num(r.balanced_accuracy)}</td>"
            f"<td class='n'>{_num(r.metrics.get('f1_macro'))}</td>"
            f"<td class='n'>{_num(r.metrics.get('roc_auc'))}</td></tr>")
    head = [("base", ""), ("método", ""), ("semente", "n"), ("algoritmo", ""),
            ("variáveis", "n"), ("fitness CV", "n"), ("acur. bal.", "n"),
            ("F1 macro", "n"), ("ROC-AUC", "n")]
    return _table(head, rows)


def _dataset_section(base: str, runs: list[Run], metodos: list[str]) -> str:
    ref = reference_run(runs)
    r0 = runs[0]
    info = []
    if r0.n_samples:
        info.append(f"{r0.n_samples} amostras")
    info.append(f"{r0.n_features_total} variáveis")
    if r0.n_classes:
        info.append(f"{r0.n_classes} classes")

    out = [f'<details id="{_e(base)}"><summary>{_e(base)} '
           f'<span class="muted">· {", ".join(info)} · referência: '
           f"{_e(_algo(ref.algorithm))}, {ref.n_features} variáveis, "
           f"acur. bal. {_num(ref.balanced_accuracy)}</span></summary>"]

    # -- por metodo
    rows = []
    for m in metodos:
        rs = [r for r in runs if r.method == m]
        if not rs:
            continue
        algos = Counter(_algo(r.algorithm) for r in rs)
        tempos = [r.seconds for r in rs if r.seconds is not None]
        rows.append(
            f"<tr><td>{_e(m)}</td><td class='n'>{len(rs)}</td>"
            f"<td class='n'>{_mean_std([r.balanced_accuracy for r in rs])}</td>"
            f"<td class='n'>{_mean_std([r.cv_fitness for r in rs])}</td>"
            f"<td class='n'>{statistics.fmean(r.n_features for r in rs):.1f}</td>"
            f"<td>{_e(', '.join(f'{a} ×{c}' for a, c in algos.most_common()))}</td>"
            f"<td class='n'>{_num(statistics.fmean(tempos), 1) if tempos else '—'}</td></tr>")
    out.append("<h3>Por método <span class='muted'>(média ± desvio entre sementes)</span></h3>")
    out.append(_table(
        [("método", ""), ("execuções", "n"), ("acur. bal. holdout", "n"),
         ("fitness CV", "n"), ("variáveis", "n"), ("algoritmos escolhidos", ""),
         ("tempo médio (s)", "n")], rows))

    # -- cada execucao
    rows = []
    for r in sorted(runs, key=lambda r: (_method_key(r.method), r.seed)):
        tag = '<span class="tag">referência</span>' if r is ref else ""
        params = "".join(f'<span class="chip">{_e(k)}={_e(_fmt_param(v))}</span>'
                         for k, v in r.params.items()) or "<span class='muted'>defaults</span>"
        feats = (f"{r.n_features}/{r.n_features_total} (todas)"
                 if r.n_features == r.n_features_total
                 else f"{r.n_features}/{r.n_features_total}: " + ", ".join(r.features))
        rows.append(
            f"<tr{' class=ref' if r is ref else ''}><td>{_e(r.method)}{tag}</td>"
            f"<td class='n'>{r.seed}</td><td>{_e(_algo(r.algorithm))}</td>"
            f"<td class='n'>{_num(r.cv_fitness)}</td>"
            f"<td class='n'>{_num(r.balanced_accuracy)}</td>"
            f"<td class='wrap'>{params}</td><td class='wrap'>{_e(feats)}</td></tr>")
    out.append("<h3>Cada execução</h3>")
    out.append(_table(
        [("método", ""), ("semente", "n"), ("algoritmo", ""), ("fitness CV", "n"),
         ("acur. bal.", "n"), ("hiperparâmetros", ""), ("variáveis", "")], rows))

    # -- frequencia das variaveis no metodo da referencia
    mesmas = [r for r in runs if r.method == ref.method]
    if any(r.n_features < r.n_features_total for r in mesmas):
        cont = Counter(f for r in mesmas for f in r.features)
        n = len(mesmas)
        rows = []
        for f, c in sorted(cont.items(), key=lambda kv: (-kv[1], kv[0])):
            rows.append(f"<tr><td>{_e(f)}</td><td class='n'>{c}/{n}</td>"
                        f"<td><span class='bar' style='width:{c / n * 120:.0f}px'></span></td></tr>")
        nunca = r0.n_features_total - len(cont)
        out.append(f"<h3>Variáveis mais escolhidas "
                   f"<span class='muted'>({_e(ref.method)}, {n} execução(ões)"
                   f"{f'; {nunca} variável(is) nunca escolhida(s)' if nunca else ''})"
                   f"</span></h3>")
        out.append(_table([("variável", ""), ("execuções", "n"), ("", "")], rows))

    out.append("</details>")
    return "".join(out)


def render_html(runs: list[Run], results_dir: Path) -> str:
    grupos = _by_dataset(runs)
    metodos = sorted({r.method for r in runs}, key=_method_key)
    sementes = sorted({r.seed for r in runs})
    orcamentos = sorted({r.budget_max for r in runs if r.budget_max})
    agora = datetime.now().strftime("%d/%m/%Y %H:%M")

    kpis = [
        (len(runs), "execuções"),
        (len(grupos), "bases"),
        (len(metodos), "métodos"),
        (", ".join(map(str, sementes)), "sementes"),
        (", ".join(map(str, orcamentos)) or "—", "orçamento (avaliações)"),
    ]
    aviso = ""
    if len(orcamentos) > 1:
        aviso = ("<p><b>Atenção:</b> há execuções com orçamentos diferentes nesta "
                 "pasta; a comparação entre métodos pressupõe orçamento igual.</p>")

    partes = [
        "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>Resumo EvoForest</title><style>{CSS}</style></head><body><main>",
        "<h1>Resumo dos resultados</h1>",
        f"<p class='sub'>Gerado em {agora} a partir de <code>{_e(results_dir)}</code>. "
        "Nenhum modelo foi treinado para produzir esta página.</p>",
        "<div class='kpis'>" + "".join(
            f"<div class='kpi'><b>{_e(v)}</b><span>{_e(t)}</span></div>" for v, t in kpis)
        + "</div>", aviso,
        "<h2>Modelo de referência por base</h2>",
        "<p class='muted'>Execução de maior <b>fitness em validação cruzada</b> — o "
        "critério que a busca otimiza. O holdout não participa da escolha; ele só "
        "mede o resultado.</p>",
        _references(grupos),
    ]
    if len(metodos) > 1:
        partes += [
            "<h2>Comparação entre métodos</h2>",
            "<p class='muted'>Acurácia balanceada no holdout, média das sementes. "
            "Em destaque, o melhor de cada base.</p>",
            _overview(grupos, metodos),
        ]
    partes.append("<h2>Detalhes por base</h2>"
                  "<p class='muted'>Clique numa base para ver hiperparâmetros e "
                  "variáveis de cada execução.</p>")
    partes += [_dataset_section(b, rs, metodos) for b, rs in grupos.items()]
    partes.append("</main></body></html>")
    return "".join(partes)


def write_summary(results_dir: Path | str, out_dir: Path | str | None = None
                  ) -> tuple[Path, Path] | None:
    """Gera `resumo.html` e `resumo.csv` a partir dos JSON de `results_dir`.
    Devolve os caminhos, ou None se a pasta nao tem resultado nenhum."""
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir else results_dir
    runs = load_runs(results_dir)
    if not runs:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path, csv_path = out_dir / HTML_NAME, out_dir / CSV_NAME
    html_path.write_text(render_html(runs, results_dir), encoding="utf-8")
    write_csv(runs, csv_path)
    return html_path, csv_path
