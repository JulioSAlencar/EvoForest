# Custo e validação do experimento

Medições feitas durante a execução do benchmark arquivado em `paper/`.
Documento histórico: descreve o que **foi** rodado, e não como rodar — para
isso, [`../docs/USO.md`](../docs/USO.md).

---


### 1. ✅ `openml_id` resolvidos e fixados

Os 10 campos `openml_id` de `config/datasets.yaml` estão preenchidos e
verificados contra a API do OpenML. Reverificar a qualquer momento:

```bash
python experiments/resolve_datasets.py            # consulta e confere
python experiments/resolve_datasets.py --markdown # tabela pronta para o TCC
python experiments/resolve_datasets.py --write    # (re)preenche o YAML
```

`--write` edita linha a linha, preservando os comentários do arquivo (que são
parte da documentação do experimento). **Revise o diff e versione**: é isso que
torna o experimento reproduzível por terceiros.

O resolvedor **aborta** com `esperado / obtido / diferença` se a base carregada
não bater com o bloco `expected` do YAML, em vez de corrigir em silêncio.

### 2. ✅ Parametrização do `ga_pso` decidida

`4 ciclos × (GA 14×3 + PSO 8×4)`, custo nominal 297 ≤ 300. Derivação em §13.9,
evidência bruta em [`validacao/calibracao/`](../validacao/calibracao/LEIA-ME.md).

Confirmado na prática: as 30 execuções de `ga_pso` completaram **4/4 ciclos**,
com consumo médio de 260 avaliações (o resto foi cache hit).

### 3. ✅ Custo real medido

A projeção do `--pilot` usa `breast_cancer`, a base mais barata (569 amostras).
`adult` (15 mil) e `credit-card-fraud` (30 mil) custam muito mais por
avaliação. Rode um piloto nelas antes de disparar o fatorial completo.

Medições já feitas (`EVOFOREST_N_JOBS=1`):

Custo marginal medido por base (diferença entre execuções de 40 e 10
avaliações, o que isola o tempo de carga), com `EVOFOREST_N_JOBS=1`:

| Base | s/avaliação | 300 avaliações |
|---|---:|---:|
| blood-transfusion-service-center | 0,36 | 1,8 min |
| climate-model-simulation-crashes | 0,58 | 2,9 min |
| credit-g | 0,65 | 3,3 min |
| breast_cancer | 0,72 | 3,6 min |
| qsar-biodeg | 1,06 | 5,3 min |
| kc1 | 1,19 | 5,9 min |
| phoneme | 1,86 | 9,3 min |
| adult | 1,89 | 9,5 min |
| spambase | 3,49 | 17,5 min |
| credit-card-fraud | 14,28 | 71,4 min |

**Projeção do fatorial completo (180 execuções): ~39 h de CPU** — 17,7 h nas
nove bases e 21,4 h só em `credit-card-fraud`. O custo é dominado pelo produto
amostras × atributos × folds, não pelo número de amostras isolado: `spambase`,
com 3.680 amostras, custa quase o dobro de `adult`, com 12.000.

A projeção que o `run_batch.py` imprime após um lote de método `default` é
inflada: com uma única avaliação por execução, o tempo de carga da base não é
amortizado. Use a tabela acima.

**Custo realizado: 16,1 h nas 180 execuções das dez bases**, contra os ~39 h
projetados. A projeção usava `random_search`, que consome as 300 avaliações; a
média real inclui o `default` (1 avaliação) e o `grid_search` (264), que puxam
o total para baixo. A tabela acima continua válida como custo **por avaliação**
— é assim que ela deve ser lida e citada.

Realizado por base, em horas (soma das 18 execuções de cada uma):

| Base | h | | Base | h |
|---|---:|---|---|---:|
| credit-card-fraud | 6,74 | | kc1 | 0,94 |
| spambase | 2,49 | | qsar-biodeg | 0,93 |
| phoneme | 1,55 | | breast_cancer | 0,59 |
| adult | 1,42 | | credit-g | 0,57 |
| | | | climate-model-crashes | 0,49 |
| | | | blood-transfusion | 0,42 |

`credit-card-fraud` foi executada por último, em 21/09/2026, e custou **6,74 h**
— 42% do experimento inteiro, contra as 21,4 h projetadas. A projeção errou
para cima pelo mesmo motivo das outras: ela supunha 300 avaliações em todos os
métodos, e o `ga_pso` (270–275) e o `grid_search` (264) gastam menos.

### 4. Estado de validação

- **50 testes passando** (44 rápidos, 6 lentos).
- Piloto de pipeline (9 bases × 6 métodos, orçamento 20): 0 erros — encontrou
  e fechou um bug real de detecção de colunas categóricas (§II.8.4).
- Piloto do protocolo real (1 base × 6 métodos × orçamento 300): 6/6 sem erro,
  4/4 ciclos no `ga_pso`.
- **Experimento final: 180/180 execuções sem erro**, nenhuma
  `<<< CONFIG DIVERGENTE`, nenhuma truncada por `BudgetExhausted`; 4/4 ciclos
  nas 30 execuções de `ga_pso`.
- Pipeline de análise roda ponta a ponta sobre `results/` e produz Friedman,
  Nemenyi, Wilcoxon-Holm, curvas e diagrama de CD.

Os dados dos pilotos estão em `validacao/` e **não são resultados do TCC** —
orçamentos reduzidos, poucas bases, uma semente. Só `results/` conta. Ver
[`validacao/LEIA-ME.md`](validacao/LEIA-ME.md).

---
