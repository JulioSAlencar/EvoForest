#!/usr/bin/env python3
"""Pos-hoc controle-contra-o-resto (Demsar, 2006).

Complementa analyze_results.py. Em vez das k(k-1)/2 = 15 comparacoes
todos-contra-todos, compara APENAS o metodo de controle contra os demais
(k-1 = 5). Duas consequencias:

  - Holm passa a corrigir por 5 e nao por 15: o limiar do primeiro passo
    sobe de alpha/15 = 0.0033 para alpha/5 = 0.0100. Com 9 pares o menor p
    possivel do Wilcoxon exato e 2/2^9 = 0.0039, que so cabe no limiar
    maior. Com a familia de 15 nenhum par podia ser significativo, por
    construcao, quaisquer que fossem os dados.
  - A diferenca critica do diagrama passa a ser a do Bonferroni-Dunn, com
    q = z_{alpha/(2(k-1))} em vez do q do Nemenyi.

A escolha da familia precisa ser justificada pelo DESENHO, nao pelo
resultado: o trabalho tem um metodo proposto e cinco baselines, e a
pergunta de pesquisa nao envolve comparar baselines entre si.

PISO POR COMPARACAO (v2). O Wilcoxon descarta pares com diferenca exata
zero, entao o n efetivo cai e o piso sobe. Uma metrica com muitos empates
-- eff95 e o caso -- pode ficar sem resolucao mesmo com N = 10 bases: com
4 empates sobram 6 pares e o menor p atingivel e 2/2^6 = 0.031, acima do
limiar de Holm. Nessas linhas "nao significativo" NAO e evidencia de
equivalencia; e o teste avisando que nao foi consultado. A coluna 'piso'
e a marca '!' existem para que isso nao passe batido.

Uso:
    python posthoc_controle.py --matriz analysis/matriz_best_fitness.csv
    python posthoc_controle.py --matriz analysis/matriz_balanced_accuracy.csv \
                               --controle ga_pso --alpha 0.05
    python posthoc_controle.py --matriz analysis/matriz_eff95.csv --menor-e-melhor
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon


def carregar(caminho: str, menor_e_melhor: bool) -> pd.DataFrame:
    df = pd.read_csv(caminho, index_col=0)
    df = df.select_dtypes(include=[np.number]).dropna(axis=0, how="any")
    if df.empty:
        sys.exit(f"ERRO: {caminho} nao tem linhas completas (toda base precisa "
                 "de todos os metodos).")
    if menor_e_melhor:
        df = -df
    return df


def piso_wilcoxon(n_efetivo: int) -> float:
    """Menor p bilateral atingivel pelo Wilcoxon exato com n pares nao nulos."""
    if n_efetivo < 1:
        return 1.0
    return min(1.0, 2.0 / (2 ** n_efetivo))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matriz", required=True,
                    help="CSV base x metodo gerado por analyze_results.py")
    ap.add_argument("--controle", default="ga_pso")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--menor-e-melhor", action="store_true",
                    help="inverte o sentido da metrica (ex.: eff95)")
    args = ap.parse_args()

    df = carregar(args.matriz, args.menor_e_melhor)
    if args.controle not in df.columns:
        sys.exit(f"ERRO: coluna '{args.controle}' ausente. Colunas: "
                 f"{list(df.columns)}")

    n, k = df.shape
    ranks = df.rank(axis=1, ascending=False).mean()
    q = norm.ppf(1 - args.alpha / (2 * (k - 1)))
    cd = q * np.sqrt(k * (k + 1) / (6 * n))

    print(f"\nmatriz    : {args.matriz}")
    print(f"controle  : {args.controle}")
    print(f"N = {n} bases | k = {k} metodos | familia = {k - 1} comparacoes")
    print(f"CD Bonferroni-Dunn = {cd:.3f}  (q = {q:.4f})")

    print("\nranks medios (1 = melhor):")
    for m, v in ranks.sort_values().items():
        marca = "  <- controle" if m == args.controle else ""
        print(f"  {m:24} {v:5.2f}{marca}")

    linhas = []
    for m in df.columns:
        if m == args.controle:
            continue
        d = df[args.controle] - df[m]
        n_ef = int((d != 0).sum())
        if n_ef == 0:
            stat, p = float("nan"), 1.0
        else:
            stat, p = wilcoxon(df[args.controle], df[m], method="exact")
        linhas.append({"baseline": m, "p": float(p), "W": float(stat),
                       "vit": int((d > 0).sum()), "der": int((d < 0).sum()),
                       "emp": int((d == 0).sum()), "neff": n_ef,
                       "piso": piso_wilcoxon(n_ef),
                       "drank": float(abs(ranks[m] - ranks[args.controle]))})
    linhas.sort(key=lambda r: r["p"])

    print(f"\n{'baseline':24}{'p exato':>10}{'piso':>9}{'Holm':>9}{'sig':>6}"
          f"{'V-D-E':>10}{'n_ef':>6}{'d rank':>9}{'>CD':>6}")
    rejeita = True
    sem_resolucao = []
    for i, r in enumerate(linhas):
        lim = args.alpha / (len(linhas) - i)
        if not (rejeita and r["p"] <= lim):
            rejeita = False            # Holm para na primeira falha
        sig = "SIM" if rejeita else "nao"
        no_piso = r["p"] <= r["piso"] * 1.000001
        if no_piso and sig == "nao":
            sem_resolucao.append(r["baseline"])
        vde = f"{r['vit']}-{r['der']}-{r['emp']}"
        print(f"{r['baseline']:24}{r['p']:>10.5f}"
              f"{r['piso']:>8.5f}{'!' if no_piso else ' '}"
              f"{lim:>9.5f}{sig:>6}{vde:>10}{r['neff']:>6}{r['drank']:>9.2f}"
              f"{'SIM' if r['drank'] > cd else 'nao':>6}")

    if sem_resolucao:
        print("\n" + "=" * 70)
        print("ATENCAO: o p esta no piso do teste (marca '!') e ainda assim nao")
        print("passa em Holm nestas comparacoes:")
        for b in sem_resolucao:
            print(f"  - {args.controle} vs {b}")
        print("Sao varridas perfeitas: o sinal e unanime entre as bases nao")
        print("empatadas, e mesmo assim nenhum p menor era atingivel. Aqui")
        print("'nao significativo' NAO afirma equivalencia -- afirma que o")
        print("teste ficou sem resolucao, por empates ou por N pequeno.")
        print("Reportar essas linhas como ausencia de diferenca seria erro.")
        print("=" * 70)

    print("\n'p exato': Wilcoxon pareado bilateral, metodo exato.")
    print("'piso'   : menor p atingivel com n_ef pares nao nulos = 2/2^n_ef.")
    print(f"'Holm'   : limiar do passo, sobre a familia de {k - 1} comparacoes.")
    print("'V-D-E'  : vitorias-derrotas-empates do controle.")
    print("'>CD'    : separacao pelo Bonferroni-Dunn (ranks medios).")
    print("Quando '>CD' e 'sig' discordam, a pareada e a mais confiavel:")
    print("ranks medios dependem do conjunto de metodos incluido")
    print("(Benavoli, Corani & Mangili, 2016).\n")


if __name__ == "__main__":
    main()