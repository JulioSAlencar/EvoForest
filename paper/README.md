# `paper/` — o benchmark executado

O experimento do TCC, do jeito que rodou: **180 execuções** (10 bases × 6
métodos × 3 sementes × 300 avaliações), **16,1 h** de CPU com
`EVOFOREST_N_JOBS=1`, **0 erros**. Concluído em 21/09/2026.

| Arquivo | O que é |
|---|---|
| [`docs/RESULTADOS.md`](docs/RESULTADOS.md) | **comece por aqui** — as tabelas, os testes e o que eles sustentam |
| [`docs/CUSTO_EXPERIMENTO.md`](docs/CUSTO_EXPERIMENTO.md) | custo medido por base, projetado vs realizado |
| `results/` | os 180 JSON, um por execução, com histórico completo de avaliações |
| `analysis/` | tabelas, `estatistica.json`, curvas e diagrama de CD — **derivados**, refazíveis |
| `scripts/posthoc_controle.py` | pós-hoc controle-contra-o-resto (família de 5, não de 15) |
| `validacao/` | pilotos e calibração — **não são resultados do TCC**, ver [`validacao/LEIA-ME.md`](validacao/LEIA-ME.md) |

## Refazer a análise (segundos; não treina modelo nenhum)

```bash
evoforest analyze --results-dir paper/results --out-dir paper/analysis
python paper/scripts/posthoc_controle.py --matriz paper/analysis/matriz_best_fitness.csv
python paper/scripts/posthoc_controle.py --matriz paper/analysis/matriz_balanced_accuracy.csv
python paper/scripts/posthoc_controle.py --matriz paper/analysis/matriz_eff95.csv --menor-e-melhor
```

## Refazer o experimento (~16 h de CPU)

```bash
EVOFOREST_N_JOBS=1 evoforest benchmark --model cash --seeds 0,1,2 \
    --budget 300 --results-dir paper/results
```

O lote **pula o que já tem JSON**: apagar um arquivo e rodar de novo refaz só
aquela execução.

## O resultado em uma frase

O `ga_pso` lidera o fitness de validação cruzada em 7 das 10 bases (posto médio
1,50, significativo contra os cinco baselines) e cai para 3º no holdout (3,40).
A busca faz o que promete; o ganho não sobrevive à generalização — e o
mecanismo está em [`docs/RESULTADOS.md`](docs/RESULTADOS.md) §3.3.
