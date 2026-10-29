# Calibração do orçamento do GA+PSO — NÃO são resultados do TCC

Execuções feitas para **fixar a parametrização do método antes** dos
experimentos finais. Uma única semente (42), duas a quatro bases. Balanced
accuracy e fitness estão nos JSON mas **não** entraram no critério de escolha:
selecionar parâmetros pelo desempenho em uma base seria ajustar a metodologia
aos dados.

Análise completa e decisão: `../docs/ALTERACOES_TCC.md` §II.7.

| Diretório | Configuração |
|---|---|
| `breast_cancer_D`, `digits_D` | defaults (5c × GA 20×3 + PSO 15×3) — nominal 526, trunca em 3/5 ciclos |
| `breast_cancer_A2` … `breast_cancer_B8` | escada de `n_cycles` de 2 a 8, repartição GA/PSO ≈ 57% |
| `*_C4` | **configuração escolhida**: 4c × (GA 14×3 + PSO 8×4), nominal 297 |
| `*_C4b` | alternativa descartada: 4c × (GA 14×3 + PSO 10×3) |

Reproduzir a derivação dos candidatos:

```bash
python experiments/calibrate_budget.py
```
