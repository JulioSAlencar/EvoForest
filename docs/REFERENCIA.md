# EvoForest — Referência Técnica

Como cada peça do código funciona e por quê. Para rodar, veja
[`USO.md`](USO.md); para o método em si, [`COMO_FUNCIONA.md`](COMO_FUNCIONA.md).

---

## Sumário

1. [O que é o projeto](#1-o-que-é-o-projeto)
2. [Conceitos que atravessam o código](#2-conceitos-que-atravessam-o-código)
3. [Estrutura de arquivos](#3-estrutura-de-arquivos)
4. [Cada arquivo em detalhe](#4-cada-arquivo-em-detalhe)
5. [Fluxo de execução ponta a ponta](#5-fluxo-de-execução-ponta-a-ponta)
6. [API dos módulos](#6-api-dos-módulos)
7. [Testes](#7-testes)
8. [Glossário](#8-glossário)
9. [Decisões de implementação](#9-decisões-de-implementação)
10. [Base local (ARFF)](#10-base-local-arff)
11. [Blindagem da parametrização do GA+PSO](#11-blindagem-da-parametrização-do-gapso)

---

## 1. O que é o projeto

**EvoForest** é uma ferramenta de AutoML que trata três decisões normalmente
tomadas em separado como **um único problema de otimização**:

| Decisão | Espaço | Quem otimiza |
|---|---|---|
| Qual algoritmo usar (RF, XGBoost, LightGBM) | discreto | GA (gene de modelo) |
| Quais variáveis usar | binário, `{0,1}^d` | GA (máscara) |
| Quais hiperparâmetros usar | contínuo, `[0,1]^K` | PSO |

A formulação é uma instância do **CASH** (*Combined Algorithm Selection and
Hyperparameter optimization*) restrita à família de modelos baseados em
árvores, resolvida por um **esquema alternado GA + PSO** sob **orçamento fixo
de avaliações**.

O projeto tem dois usos, e a organização reflete isso:

- **usar**: `evoforest run` nos seus dados devolve um modelo treinado;
- **comparar**: `evoforest benchmark` + `evoforest analyze` respondem se o
  método é melhor do que a alternativa, e é para isso que os baselines existem.

### Desenho de ablação

| Método | Conjunto? | Adaptativo? | Onde está |
|---|---|---|---|
| `default` | não | não | `baselines.py` |
| `grid_search` | não | não | `baselines.py` |
| `random_search` | não | não | `baselines.py` |
| `sequential_fs_hpo` | não | parcial | `baselines.py` |
| `random_search_joint` | **sim** | não | `baselines.py` (flag) |
| `ga_pso` | **sim** | **sim** | `hybrid.py` |

- `random_search_joint` **vs** `random_search` → isola o efeito de ser **conjunto**.
- `ga_pso` **vs** `random_search_joint` → isola o efeito de ser **adaptativo**.

Sem esses dois pontos de apoio, um eventual ganho do `ga_pso` não pode ser
atribuído a nada.

O que os dados disseram no benchmark executado está em
[`../paper/docs/RESULTADOS.md`](../paper/docs/RESULTADOS.md): o `ga_pso` lidera com folga
em fitness de validação cruzada (rank 1,50 de 6) e cai para o terceiro lugar no
holdout — o ganho existe na busca e não sobrevive à generalização. Vale ler
antes de mexer no código: o achado condiciona o que faz sentido melhorar.

---

## 2. Conceitos que atravessam o código

Quatro decisões de projeto explicam quase todo o resto. Vale entendê-las antes
de ler qualquer arquivo.

### 2.1 Normalização para o hipercubo unitário

**Todo** hiperparâmetro é representado internamente como um real em `[0, 1]`.
A tradução para o valor real acontece só no `decode()`:

```
u = 0.0  ──decode──▶  n_estimators = 50      (int, linear 50..300)
u = 1.0  ──decode──▶  n_estimators = 300
u = 0.5  ──decode──▶  learning_rate ≈ 0.055  (float, LOG-uniforme 0.01..0.3)
u = 0.7  ──decode──▶  criterion = "entropy"   (categórico, 2 escolhas)
```

**Por quê:** o PSO move partículas em `[0,1]^k` sem precisar saber que
`max_depth` é inteiro entre 2 e 30 e que `learning_rate` é log-uniforme.
Toda a complexidade de tipo fica isolada em um lugar só (`Param.decode`).

O `decode` também **clipa** para `[0,1]`, o que torna o sistema robusto a
partículas que escapem do hipercubo (mas o clip explícito no PSO continua
obrigatório — ver §8.2).

### 2.2 Espaço hierárquico (CASH)

Uma solução é o par `(s, h)`:

```
s = [1 0 1 1 0 ... ]          máscara binária de variáveis, comprimento d
h = [ g | p₁ p₂ p₃ p₄ p₅ p₆ p₇ ]   comprimento 1 + K, K = max(kᵢ) = 7 → dim = 8
      ↑    ↑
      │    └─ hiperparâmetros; o modelo escolhido usa as primeiras kᵢ
      └────── gene de modelo: [0,⅓)→RF, [⅓,⅔)→XGBoost, [⅔,1]→LightGBM
```

Cada modelo consome as primeiras `kᵢ` dimensões; as demais ficam **inativas**
— existem no vetor, mas não influenciam o modelo treinado.

```
RF        (k=6):  h[1..6] ativas,  h[7] inativa
XGBoost   (k=7):  h[1..7] ativas
LightGBM  (k=7):  h[1..7] ativas
```

**Consequência crítica:** a semântica das dimensões é **condicional ao gene de
modelo**. `h[3]` é `min_samples_split` no RF e `learning_rate` no XGBoost.

### 2.3 Por que o gene de modelo pertence ao GA e não ao PSO

Essa é *a* decisão de modelagem do trabalho, e o argumento é:

> Se uma partícula do PSO atravessasse a fronteira entre modelos no meio da
> trajetória, sua **velocidade acumulada** passaria a apontar para um espaço
> com outra semântica, e o termo de inércia viraria ruído.
>
> No GA, trocar de modelo é uma **mutação pontual** — descontínua por
> natureza, que é exatamente o que o operador faz.

Isso é aplicado mecanicamente por `CASHSpace.active_dims()`, que **exclui
`h[0]` de propósito** da lista de dimensões que o PSO pode mover. Existe um
teste dedicado a garantir isso (`test_cash_dimensoes_ativas_excluem_o_gene_de_modelo`).

### 2.4 Orçamento como moeda única

Todos os métodos recebem o **mesmo número de avaliações** (default: 300). Uma
"avaliação" = uma chamada de fitness que resulta em treinamento efetivo,
mesmo que envolva 5 folds de CV internamente.

Três regras:

- **Cache hit não consome orçamento** (não houve treinamento novo). Registrado
  separadamente em `budget.cache_hits`.
- **Máscara vazia não consome orçamento** (nem chega a treinar; devolve `-1.0`).
- Quando o saldo acaba, `budget.spend()` levanta `BudgetExhausted`, que
  interrompe o otimizador de onde estiver — inclusive no meio de uma geração.

É isso que torna a comparação justa: Grid Search não tem "gerações", GA tem,
e mesmo assim ambos são medidos na mesma escala de custo.

### 2.5 Protocolo experimental — o holdout é intocável

```
base ──[80/20 estratificado, semente fixa]──▶  TREINO  │  HOLDOUT
                                                 │           │
                        CV estratificada (5 ou 3 folds)      │
                        = função de fitness                  │
                                 ▼                           │
                        busca inteira acontece aqui          │
                                 ▼                           │
                        melhor (s, h) encontrado             │
                                 ▼                           │
                        retreina no treino completo ─────────▶ métricas
                                                          (UMA única vez)
```

O otimizador **nunca** vê o holdout. Só `FitnessFunction.evaluate_holdout()`
toca nele, e só depois que a busca terminou. A mesma regra vale para todos os
baselines — senão a comparação seria injusta.

Há um teste que verifica que a `FitnessFunction` sequer guarda referência ao
conjunto de teste (`test_holdout_nunca_vaza_para_o_fitness`).

**Folds adaptativos:** 5 folds por padrão, 3 se a base tiver > 5.000 amostras.
Puro controle de custo — regra que precisa estar documentada na metodologia.

### 2.6 A função de aptidão

```
fitness(s, h) = BA_cv(s, h) − α · (|s| / d)
```

- `BA_cv` — acurácia balanceada média em CV estratificada sobre o **treino**
- `|s|` — nº de variáveis ativas; `d` — total de variáveis
- `α = 0.01` (default)

O termo de penalização é um **critério de desempate**, não um objetivo. Com
α = 0,01, a penalização máxima vale 0,01 na escala da BA: entre duas soluções
equivalentes vence a mais enxuta, mas a busca nunca sacrifica desempenho
relevante para cortar variáveis.

Uma única métrica escalar guia a busca. As outras (F1, precisão, recall,
AUC-ROC) são **reportadas**, não otimizadas — otimizar várias seria um
problema multiobjetivo, fora do escopo.

---

---

## 3. Estrutura de arquivos

### 3.1 Estrutura real

```
EvoForest/
├── README.md                     visão geral e uso
├── pyproject.toml                empacotamento, entry point da CLI, pytest
├── requirements.txt              equivalente a `pip install -e ".[analysis,dev]"`
│
├── docs/
│   ├── USO.md                    guia prático, com os comandos prontos
│   ├── COMO_FUNCIONA.md          o método e o porquê de cada peça
│   └── REFERENCIA.md             este arquivo
│
├── src/evoforest/
│   ├── __init__.py               reexports (Budget, FitnessFunction, get_space…)
│   ├── __main__.py               `python -m evoforest`
│   ├── budget.py                 contador de avaliações — a moeda comum
│   ├── data.py                   carregadores + protocolo 80/20 estratificado
│   ├── catalog.py                nome de base → como carregá-la
│   ├── tuning.py                 deriva a parametrização do GA+PSO do orçamento
│   ├── modeling.py               pré-processamento + estimador
│   ├── fitness.py                função de aptidão, cache, avaliação de holdout
│   ├── search_spaces.py          espaços em [0,1]^k e espaço hierárquico CASH
│   ├── optimizers/
│   │   ├── __init__.py           REGISTRY
│   │   ├── base.py               Optimizer, Result
│   │   ├── baselines.py          default, Grid, Random, sequencial FS→HPO
│   │   └── hybrid.py             ciclo alternado GA+PSO
│   └── cli/
│       ├── main.py               dispatcher dos subcomandos
│       ├── run.py                uma execução → um JSON (+ modelo exportado)
│       ├── benchmark.py          lote retomável + projeção de custo
│       ├── analyze.py            Friedman, Nemenyi, Wilcoxon-Holm, curvas, CD
│       ├── datasets.py           catálogo e verificação dos IDs do OpenML
│       └── calibrate.py          que parametrização cabe no orçamento
│
├── config/datasets.yaml          catálogo de bases + protocolo experimental
├── tests/
│   ├── conftest.py               coloca src/ no path
│   ├── test_core.py              infraestrutura (17 testes)
│   ├── test_hybrid.py            invariantes do motor GA+PSO (20 testes)
│   └── test_datasets_locais.py   ARFF local + repasse da parametrização (13)
├── datasets/                     bases baixadas à mão (não versionadas)
├── results/                      saída das suas execuções (não versionada)
│
└── paper/                        o benchmark executado, arquivado
    ├── results/                    180 JSON
    ├── analysis/                   tabelas e figuras
    ├── validacao/                  execuções de apoio
    ├── docs/RESULTADOS.md          o que os números dizem
    ├── docs/CUSTO_EXPERIMENTO.md   custo medido por base
    └── scripts/posthoc_controle.py pós-hoc controle-contra-o-resto
```

### 3.2 Onde a CLI encosta na biblioteca

A regra é que `cli/` **não contém método**: ele monta argumentos, chama a
biblioteca e formata saída. Quem quiser usar o EvoForest como biblioteca,
dentro de um script próprio, importa de `evoforest` diretamente e não perde
nada — é o que os testes fazem.

### 3.3 Mapa de dependências

```
                     ┌──────────────────┐
                     │  search_spaces   │  Param, SearchSpace, CASHSpace
                     │      .py         │  SPACES, get_space()
                     └────────┬─────────┘
                              │ decode / sample / center / active_dims
                              ▼
   budget.py ───────▶ ┌──────────────────┐ ◀─────── modeling.py
   Budget             │   fitness.py     │          apply_mask
   BudgetExhausted    │ FitnessFunction  │          build_pipeline
                      └────────┬─────────┘
                               │ fitness(mask, h) → float
                               ▼
                      ┌──────────────────┐
                      │ optimizers/base  │  Optimizer, Result
                      │      .py         │  run() / all_features() / random_mask()
                      └───┬──────────┬───┘
                          │          │
              ┌───────────▼──┐    ┌──▼──────────┐
              │ baselines.py │    │  hybrid.py  │
              │ Default      │    │ Alternating │
              │ RandomSearch │    │   GAPSO     │
              │ GridSearch   │    └─────────────┘
              │ SequentialFS │
              └──────────────┘
                          │
                          ▼
                   optimizers/__init__.REGISTRY
                          │
      catalog.py ─┐       │       ┌─ tuning.py (parametrização do GA+PSO)
      data.py ────┼───────▼───────┘
                  │  cli/run.py   │ 1 JSON por execução (+ .joblib opcional)
                  └───────┬───────┘
                          │
              ┌───────────▼───────────┐     ┌──────────────┐
              │  cli/benchmark.py     │────▶│ cli/analyze  │
              │  loop + projeção      │     │ estatística  │
              └───────────────────────┘     └──────────────┘
```

---

## 4. Cada arquivo em detalhe

### 4.1 `search_spaces.py` — os espaços de busca

**Serve para:** definir *o que* pode ser otimizado e traduzir vetores `[0,1]`
em hiperparâmetros reais.

#### `Param` (dataclass)

Um hiperparâmetro. Três tipos via `kind`:

| `kind` | Campos usados | `decode(u)` faz |
|---|---|---|
| `"int"` | `low`, `high`, `log` | interpola e arredonda para inteiro |
| `"float"` | `low`, `high`, `log` | interpola (linear ou log) |
| `"cat"` | `choices` | indexa a tupla de escolhas |

Com `log=True` a interpolação é feita no espaço logarítmico —
`exp(log(low) + u·(log(high) − log(low)))` — que é o correto para
`learning_rate` e termos de regularização.

`decode` sempre clipa `u` para `[0,1]` primeiro. É por isso que
`space.decode(np.array([-5.0, 5.0, ...]))` não quebra.

#### `SearchSpace` — espaço de um modelo só

Interface: `__len__`, `names`, `decode`, `sample`, `center`, `active_dims`,
`grid`, `describe`.

`decode()` devolve `(nome_do_modelo, params)` — **a mesma assinatura do
CASHSpace**. Isso é deliberado: o resto do sistema não precisa saber com qual
dos dois está lidando.

- `center()` → vetor de `0.5` (o "meio" do espaço, usado como hiperparâmetros default)
- `active_dims()` → todas as dimensões
- `grid(p)` → produto cartesiano `p^k` pontos, para o Grid Search

#### `CASHSpace` — espaço hierárquico

`is_hierarchical = True`. Layout: `h[0]` = gene, `h[1:1+K]` = parâmetros.

Métodos próprios:

- `model_index(gene)` — mapeia `[0,1]` → índice em `MODEL_NAMES`
- `model_of(u)` — nome do modelo de um vetor
- `gene_for_model(nome)` — devolve `(idx + 0.5) / n_models`, ou seja, o
  **centro** da faixa daquele modelo. Não a fronteira: evita que
  perturbações numéricas mudem o modelo escolhido.

Métodos com comportamento especial:

- `center()` — **não** usa `0.5` no gene. Usa `gene_for_model(models[0])`, para
  que o baseline `default` seja determinístico e sempre caia no primeiro
  modelo, em vez de escolher arbitrariamente o modelo do meio.
- `active_dims(u)` — devolve `arange(1, 1+k)` do modelo atual. **Exclui o gene
  (índice 0)** e as dimensões inativas.
- `grid(p)` — **levanta `NotImplementedError` de propósito.** Uma grade
  cartesiana sobre um espaço hierárquico não faz sentido (as dimensões mudam
  de significado). O `GridSearch` contorna isso rodando uma grade por modelo.
  Há um teste que exige essa recusa explícita.

#### `SPACES` — as definições concretas

| Modelo | k | Hiperparâmetros |
|---|---|---|
| `random_forest` | 6 | `n_estimators` (50–300), `max_depth` (2–30), `min_samples_split` (2–40), `min_samples_leaf` (1–20), `max_features` (0.1–1.0), `criterion` (gini/entropy) |
| `xgboost` | 7 | `n_estimators` (50–300), `max_depth` (2–12), `learning_rate` (0.01–0.3, **log**), `subsample` (0.5–1.0), `colsample_bytree` (0.5–1.0), `reg_lambda` (1e-3–10, **log**), `min_child_weight` (1e-2–20, **log**) |
| `lightgbm` | 7 | `n_estimators` (50–300), `num_leaves` (8–256), `learning_rate` (0.01–0.3, **log**), `subsample` (0.5–1.0), `colsample_bytree` (0.5–1.0), `reg_lambda` (1e-3–10, **log**), `min_child_samples` (5–100) |

Limites baseados em Bischl et al. (2023) e na documentação de cada biblioteca.
O teto de `n_estimators` é 300 e não 500 — reduz quase pela metade o custo por
avaliação sem alterar conclusões.

**Logo, `K = 7` e `dim(h) = 8`.**

#### `get_space(model_name)`

Ponto de entrada único. `"cash"` → `CASHSpace`; nome de modelo → `SearchSpace`
daquele modelo (modo de comparação controlada). Nome inválido → `KeyError`
com mensagem útil.

---

### 4.2 `fitness.py` — a função objetivo

**Serve para:** dar uma nota a um par `(máscara, hiperparâmetros)`, contabilizar
orçamento e — só no final — medir no holdout.

#### `FitnessFunction.__call__(mask, h) -> float`

Sequência exata:

```
1. normaliza mask→bool, h→float
2. monta chave de cache:  (tuple(mask), tuple(round(h, 4)))
   └─ CACHE HIT → registra em budget.cache_hits, devolve valor. Custo zero.
3. mask.sum() == 0?  → cacheia e devolve WORST_FITNESS (−1.0). Custo zero.
4. budget.spend(1)   → pode levantar BudgetExhausted AQUI
5. decode(h) → (modelo, params)
6. _cross_validate: build_pipeline + StratifiedKFold + cross_val_score
7. valor = score − α·(|s|/d)
8. cacheia, registra no history, atualiza best_fitness/best_solution
```

Três detalhes que a implementação ingênua esquece:

1. **O teste nunca aparece aqui.** O otimizador só vê o treino.
2. **Cache.** Metaheurísticas reavaliam a mesma solução o tempo todo por causa
   do elitismo. `CACHE_PRECISION = 4` — duas partículas a 1e-9 de distância
   produzem o mesmo modelo; tratá-las como distintas só desperdiçaria orçamento.
3. **Falha não derruba o experimento.** `_cross_validate` captura qualquer
   exceção, loga um warning e devolve `-1.0`. Um treino que estoura não pode
   matar uma execução de horas.

#### `history` — matéria-prima das curvas de convergência

Cada avaliação registra um dict:

```python
{"evaluation": 42, "cv_score": 0.9612, "fitness": 0.9512,
 "n_features": 18, "model": "xgboost", "best_so_far": 0.9512}
```

`best_so_far` é monotonicamente não decrescente — é essa a série plotada nas
curvas de convergência, com o **eixo x em nº acumulado de avaliações** e não
em gerações — é o eixo que torna métodos de estruturas diferentes
comparáveis.

#### `evaluate_holdout(X_test, y_test, mask=None, h=None) -> dict`

A **única** função que toca o teste, e roda uma vez por experimento. Retreina
no treino completo com a melhor configuração e mede:

```python
{"metrics": {"balanced_accuracy": .., "f1_macro": .., "precision_macro": ..,
             "recall_macro": .., "roc_auc": ..},   # roc_auc = None em multiclasse
 "selected_model": "lightgbm",
 "best_params": {...},
 "selected_features": [...],
 "n_features_selected": 18, "n_features_total": 30,
 "cv_fitness": 0.9512}
```

#### `safe_run(optimizer_fn, ...)`

Wrapper que engole `BudgetExhausted` e devolve `None`. Sem ele, cada
otimizador precisaria do próprio `try/except`.

---

### 4.3 `baselines.py` — os métodos de comparação

Cada classe ocupa uma linha da tabela de ablação.

#### `DefaultBaseline` (`"default"`)

Uma única avaliação: todas as variáveis, `space.center()`. **Custa 1
avaliação** e dá o piso. Se uma metaheurística com 300 avaliações não superar
isso, há bug.

⚠️ **O nome engana.** `center()` não
devolve os defaults das bibliotecas: devolve o **ponto central do espaço de
busca** — primeiro modelo da lista e cada hiperparâmetro no meio da sua faixa.
Em modo CASH isso decodifica para:

```
random_forest, n_estimators=175, max_depth=16, min_samples_split=21,
               min_samples_leaf=10, max_features=0.55, criterion='entropy'
```

Os defaults do `RandomForestClassifier` do scikit-learn seriam outros
(`n_estimators=100`, `max_depth=None`, `min_samples_split=2`,
`min_samples_leaf=1`, `max_features='sqrt'`, `criterion='gini'`).

O baseline continua válido — é uma configuração **fixa, não buscada**, que é o
papel dele na ablação —, mas **não** o descreva como "hiperparâmetros padrão da
biblioteca". A descrição correta é "configuração central do espaço de busca,
sem otimização".

#### `RandomSearch` (`"random_search"` / `"random_search_joint"`)

```python
RandomSearch(fitness, seed, optimize_features=False, p_active=0.5)
```

Com `optimize_features=True` o `name` muda para `"random_search_joint"` e a
máscara passa a ser sorteada — é essa flag única que separa as duas linhas da
tabela de ablação. Gasta 1 avaliação no ponto default e depois sorteia até o
orçamento acabar.

#### `GridSearch` (`"grid_search"`)

Grade cartesiana, todas as variáveis ativas.

`_points_for(k, budget)` acha a **maior granularidade que cabe no orçamento**:

```
points = 2
while (points+1)**k <= budget: points += 1
```

Com k = 7 e 300 avaliações: 2 pontos/dim = 128 combinações; 3 dariam 2.187.
**Esse número é argumento a favor do trabalho** — é a explosão combinatória
que motiva a existência do método.

Em espaço CASH, roda **uma grade por modelo** com o orçamento dividido
igualmente — exatamente o que um praticante faz na mão. Os pontos são
**embaralhados** (`rng.permutation`): se o orçamento acabar no meio, a porção
explorada não será um canto sistemático do espaço.

`result.extra["grids"]` registra, por modelo, `points_per_dim`, `grid_size` e
`budget_share`.

#### `SequentialFSHPO` (`"sequential_fs_hpo"`)

O representante literal da **abordagem tradicional separada** que a introdução
que o método critica. Sem ele, a crítica fica sem contraprova empírica.

```
Fase 1  ranqueia variáveis por informação mútua (filtro, custo zero de avaliação)
        testa 4 cortes: top 25%, 50%, 75%, 100% — com hiperparâmetros default
        fica com o melhor corte                          → 4 avaliações
Fase 2  Random Search sobre hiperparâmetros, MÁSCARA CONGELADA
                                                          → resto do orçamento
```

O filtro (`_rank_features`) trata colunas não numéricas com `OrdinalEncoder` e
preenche faltantes com a mediana; é calculado **só sobre o treino**. O ponto de
troca de critério está isolado nesse método.

`result.extra["sequential"]` registra os cortes testados, quantas variáveis
foram escolhidas, o fitness após a fase 1 e quantas avaliações a fase 1 gastou.

---

### 4.4 `hybrid.py` — o otimizador proposto

#### O ciclo

```
s ← todas as variáveis ativas
h ← space.center()   (primeiro modelo, parâmetros no meio)
avalia (s, h)

repita n_cycles vezes:
    ┌─ fase GA  : hiperparâmetros CONGELADOS; evolui s e h[0]
    ├─ fase PSO : s e h[0] CONGELADOS; evolui as dimensões ativas de h
    ├─ registra cycle_log
    └─ recarrega o melhor global: (s, h) ← fitness.best_solution
```

Dois detalhes fazem isso funcionar, e a ausência deles é o motivo mais comum de
a abordagem alternada não convergir:

1. **Warm start** — cada fase começa do melhor resultado da fase anterior. O
   indivíduo 0 do GA e a partícula 0 do PSO *são* essa solução, intacta.
2. **Elitismo global** — o melhor par `(s, h)` já visto nunca é perdido, então
   a curva de convergência é monotonicamente não decrescente.

A última linha do loop é o elitismo global em ação: as fases *podem* terminar
numa solução pior que a melhor já vista.

#### `_run_ga` — genes discretos

Cromossomo `(mask[d], gene_modelo)`; `h[1:]` congelado.

| Operador | Implementação | Por quê assim |
|---|---|---|
| Seleção | torneio de `tournament_size` | a aptidão pode ser negativa (`WORST_FITNESS = −1`), e a roleta exige aptidão positiva; o torneio depende só da ordem |
| Crossover | uniforme na máscara; gene de modelo herdado de um dos pais por sorteio | a média de `random_forest` com `lightgbm` não designa modelo nenhum — o gene é categórico |
| Mutação | bit-flip por gene (`mutation_rate = 1/d`) | em média um gene muta por indivíduo |
| Mutação do gene de modelo | **discreta**, salta sempre para um modelo *diferente*, no **centro** da faixa | uma perturbação contínua cairia de volta na mesma faixa quase sempre, e a taxa efetiva de troca seria muito menor que `model_mutation_rate`; o centro evita genes de fronteira |
| Elitismo | o melhor da população passa intacto | garante que a melhor aptidão não caia entre gerações |
| Reparo | `repair()` **antes** de a máscara entrar na população | nenhum indivíduo vazio chega a ser avaliado |

A prole da última geração não é gerada: ela nunca seria avaliada.

#### `_run_pso` — genes contínuos

Máscara e modelo congelados. Move **apenas** `space.active_dims(seed_h)`.

```
positions = tile(seed_h, (n,1))          partícula 0 = warm start
positions[1:, dims] = rand               só as dimensões ativas são sorteadas
velocities[:, dims] = U(−0.1, 0.1)       zero permanente fora de dims

por iteração:
    avalia → atualiza pbest e gbest
    v[dims] = w·v[dims] + c₁r₁(pbest−x)[dims] + c₂r₂(gbest−x)[dims]
    x[dims] = clip(x[dims] + v[dims], 0, 1)
```

**A restrição a `dims` é estrutural, não uma convenção:** as posições fora de
`dims` são copiadas de `seed_h` e **nunca escritas**. Logo a fase de PSO é
*incapaz* de trocar de modelo ou de perturbar dimensões inativas — não depende
de o código "lembrar" de não fazê-lo. Há dois testes que verificam isso
(`test_4_...`, `test_4b_...`).

O movimento após a última avaliação não é executado: `gbest` já está decidido.

#### Hiperparâmetros do próprio otimizador

| Parâmetro | Default | O quê |
|---|---|---|
| `n_cycles` | 5 | ciclos GA↔PSO |
| `ga_population` / `ga_generations` | 20 / 3 | tamanho e duração da fase GA |
| `pso_particles` / `pso_iterations` | 15 / 3 | tamanho e duração da fase PSO |
| `crossover_rate` | 0.9 | prob. de crossover |
| `mutation_rate` | `1/d` | em média um gene muta por indivíduo |
| `model_mutation_rate` | 0.15 | prob. de o gene de modelo saltar |
| `tournament_size` | 3 | torneio de seleção |
| `pso_w`, `pso_c1`, `pso_c2` | 0.7, 1.5, 1.5 | inércia, cognitivo, social |

⚠️ **Esses defaults custam ~526 avaliações nominais e não cabem em 300.** Ver
§9.9 para a medição e as duas saídas possíveis.

#### `cycle_log` e `_result()`

Cada ciclo registra `{cycle, evaluations, fitness_after_ga, fitness_after_pso,
n_features, model}` em `result.extra["cycles"]`, permitindo mostrar
**quanto cada fase contribuiu** — é o dado que sustenta a discussão sobre a
arquitetura alternada. `result.extra["selected_model"]` traz o modelo do melhor
vetor.

---

---

### 4.5 `cli/run.py` — uma execução

**Serve para:** rodar uma combinação `(base × modelo × otimizador × semente)`,
gravar um JSON e, opcionalmente, exportar o modelo treinado.

Fluxo:

```
set_global_seed(seed)          random.seed + np.random.seed
load_dataset(...)              CSV do usuário, catálogo, OpenML ou ARFF local
  └─ subsample opcional        estratificado, para bases grandes
make_split(dataset, seed)      80/20 estratificado
get_space(model)               "cash" ou nome de modelo
resolve_optimizer_params()     ga_pso sem flag → tuning.recommend(budget)
Budget(budget)
FitnessFunction(...)           recebe SÓ o treino
REGISTRY[optimizer](...)       instancia; --joint vira optimize_features=True
optimizer.run()                → Result
fitness.evaluate_holdout(...)  única vez que o teste é tocado
grava results/<base>__<modelo>__<otim>__seed<n>.json
export_model(...)              opcional: pipeline + variáveis + classes
```

#### Argumentos

| Flag | Default | O quê |
|---|---|---|
| `--dataset` | — | nome no catálogo ou base do scikit-learn |
| `--csv` / `--target` / `--sep` | — | dados próprios; rótulo na última coluna se omitido |
| `--openml-id` | `None` | base do OpenML fora do catálogo |
| `--model` | `cash` | `cash` / `random_forest` / `xgboost` / `lightgbm` |
| `--optimizer` | `ga_pso` | qualquer chave do `REGISTRY` |
| `--budget` | 300 | avaliações |
| `--seed` | 0 | semente global |
| `--alpha` | 0.01 | peso da penalização por variável |
| `--cv-folds` | auto | 5, ou 3 se > 5.000 amostras |
| `--max-samples` | do catálogo | subamostragem estratificada |
| `--joint` | off | `random_search` → busca conjunta |
| `--optimizer-params` | derivado | JSON com a parametrização do otimizador |
| `--results-dir` | `results` | onde gravar |
| `--export-model` | — | grava o `.joblib` |
| `--no-json` | off | não gravar o JSON |

`--dataset` e `--csv` são as duas fontes possíveis; exigir uma das duas é a
única validação de uso que o comando faz antes de trabalhar.

#### Parametrização derivada do orçamento

Sem `--optimizer-params`, o `ga_pso` recebe `tuning.recommend(budget)`. Isso
não é conveniência: os defaults da classe custam 526 submissões nominais e sob
orçamento de 300 a busca é interrompida no meio do terceiro ciclo — o método
executado não seria o método descrito. A configuração usada e **de onde ela
veio** (`optimizer_params_origin`) vão para o JSON, então a escolha nunca fica
implícita. Ver [§11](#11-blindagem-da-parametrização-do-gapso).

#### O JSON de saída

```json
{
  "dataset": {...},           "model": "cash",
  "optimizer": "ga_pso",      "seed": 0,
  "optimizer_params": {...},  "optimizer_params_origin": "derivada do orcamento de 300 avaliacoes",
  "alpha": 0.01,              "cv_folds": 5,
  "budget":   { "used": .., "cache_hits": .., "max_evaluations": .. },
  "elapsed_seconds": 412.7,
  "holdout":  { "metrics": {...}, "selected_model": "...", "best_params": {...},
                "selected_features": [...], "cv_fitness": .. },
  "optimizer_extra": { "cycles": [...], "config": {...} },
  "history": [ {"evaluation": 1, "fitness": .., "best_so_far": ..}, ... ]
}
```

Os JSON são a matéria-prima da análise estatística. **Não guarde resultados só
no terminal.**

#### O modelo exportado

`--export-model` grava um dicionário com `pipeline` (já treinado no conjunto de
treino completo), `selected_features`, `class_names`, `model`, `params`,
`holdout_metrics` e `evoforest_version`. Não basta o pipeline: sem a lista de
variáveis e os nomes das classes, quem recebe o arquivo não sabe que colunas
passar nem o que o número devolvido significa.

---

### 4.6 `cli/benchmark.py` — lote + projeção de custo

**Serve para:** rodar várias combinações em sequência e **medir o tempo real
por avaliação antes de você comprometer horas de processamento**.

Comportamentos que importam:

- **Retomável.** Pula execuções cujo JSON já existe. Pode interromper com
  Ctrl-C e recomeçar com o mesmo comando.
- **Isola cada execução em subprocesso**, então um crash não derruba o lote.
- **Traduz `random_search_joint`.** O `REGISTRY` não tem essa chave — é o mesmo
  `RandomSearch` com `optimize_features=True`. Manter uma classe só, ligada por
  uma flag, é o que garante que as duas linhas da ablação difiram em
  exatamente **um** fator.
- **Aborta se o `ga_pso` não couber no orçamento**, antes de gastar CPU.
- **Confere a configuração efetiva** gravada em cada JSON contra a pedida, e
  marca `<<< CONFIG DIVERGENTE` se diferirem.

Ao final imprime o tempo médio por avaliação e a projeção do fatorial completo;
acima de 100 horas, um aviso explícito recomendando reduzir orçamento, sementes
ou otimizadores.

---

### 4.7 `cli/analyze.py` — a análise estatística

Lê os JSON e produz `execucoes_brutas.csv`, `ablacao.csv`,
`matriz_<métrica>.csv`, `estatistica.json`, as curvas de convergência por base e
o diagrama de CD. **Não reexecuta modelos.**

Três cuidados embutidos: Friedman com bloco = base (sementes agregadas pela
média *dentro* de cada base antes do teste); só bases em que **todos** os
métodos presentes rodaram entram (`dropna`); orçamentos diferentes na mesma
pasta geram aviso.

---

### 4.8 `cli/datasets.py` e `cli/calibrate.py`

`datasets` sem flags lista o catálogo offline — é a resposta para "o que
`--dataset` aceita". Com `--verify`, carrega cada base, confere contra o bloco
`expected` do YAML e **aborta** com `esperado / obtido / diferença` se
divergir; confere também pertencimento ao OpenML-CC18, porque resolver uma base
**por nome** pode devolver uma versão fora do benchmark.

`calibrate` é aritmética pura sobre `tuning.py`: nenhum modelo é treinado. Ver
[§9.9](#99-orçamento-das-fases--configuração-calibrada).

---

### 4.9 `config/datasets.yaml` — o catálogo

Dois blocos.

**`datasets`** — cada base com `name`, `source`, `openml_id`, `role`,
`expected` e `max_samples` opcional. O campo `role` explica **por que aquela
base está no conjunto**:

| Base | Papel |
|---|---|
| `breast_cancer` | validação rápida do código; baixa dimensionalidade |
| `adult` | atributos mistos, leve desbalanceamento (subamostra 15k) |
| `credit-card-fraud` | desbalanceamento severo (ARFF local) |
| `credit-g` | 20 atributos, binária |
| `spambase` | 57 atributos redundantes → caso **favorável** à seleção |
| `qsar-biodeg` | 41 atributos numéricos, domínio químico |
| `phoneme` | 5 atributos → caso de **controle**, seleção não deve ajudar |
| `kc1` | defeitos de software, desbalanceada |
| `blood-transfusion-service-center` | pequena e difícil; testa estabilidade |
| `climate-model-simulation-crashes` | 18 atributos, forte desbalanceamento |

Os `openml_id` estão fixados e verificados. **Não altere um ID sem reverificar**
com `evoforest datasets --verify`: o experimento só é reproduzível por
terceiros porque estes números estão fixados e versionados.

**`protocol`** — `test_size: 0.2`, `budget: 300`, `alpha: 0.01`,
`seeds: [0,1,2]`, `mode: cash` e a lista dos 6 otimizadores. A CLI lê estes
valores como default, então rodar sem flags reproduz o protocolo.

---

## 5. Fluxo de execução ponta a ponta

Uma execução de `ga_pso` sobre `breast_cancer` em modo CASH:

```
 1.  evoforest run --dataset breast_cancer --model cash \
                   --optimizer ga_pso --budget 300 --seed 0
                                        │
 2.  set_global_seed(0)                 │  random + numpy
 3.  load_sklearn("breast_cancer")      │  569 amostras × 30 atributos
 4.  make_split(seed=0)                 │  455 treino / 114 holdout
 5.  get_space("cash")                  │  CASHSpace, dim = 8
 6.  Budget(300)                        │
 7.  FitnessFunction(X_train, y_train, space, budget, seed=0, alpha=0.01)
                                        │  cv_folds = 5 (569 ≤ 5000)
 8.  tuning.recommend(300)              │  4 ciclos × (GA 14×3 + PSO 8×4)
     AlternatingGAPSO(fitness, seed=0, **params)
                                        ▼
 9.  optimizer.run()
       └─ _search()
            mask ← [1]*30 ;  h ← center() = [0.1667, 0.5×7]  → RF
            fitness(mask, h)                            ← avaliação 1
            ciclo 0:  _run_ga   → evolui mask e h[0]    ← ≤42 avaliações
                      _run_pso  → evolui h[1..k]        ← ≤32 avaliações
                      cycle_log.append(...)
                      mask,h ← fitness.best_solution    ← elitismo global
            ciclo 1, 2, 3:  idem
                         (nominal 297 ≤ 300: os 4 ciclos completam, e o
                          consumo real fica abaixo disso pelos cache hits)
                                        ▼
10.  Result(best_mask, best_h, best_fitness, evaluations_used, extra)
11.  fitness.evaluate_holdout(X_test, y_test, best_mask, best_h)
                                        │  retreina no treino COMPLETO
                                        │  prediz no holdout — UMA vez
                                        ▼
12.  results/breast_cancer__cash__ga_pso__seed0.json
```

E dentro de **uma** chamada de fitness:

```
fitness(mask, h)
  ├─ chave = (tuple(mask), tuple(round(h,4)))
  ├─ cache? ──sim──▶ budget.register_cache_hit() ; return          [custo 0]
  ├─ mask vazia? ──sim──▶ return −1.0                              [custo 0]
  ├─ budget.spend(1)  ─────────────────────▶ BudgetExhausted?      [custo 1]
  ├─ space.decode(h) → ("lightgbm", {n_estimators: 214, ...})
  ├─ apply_mask(X_train, mask) → X_sub (só as colunas ativas)
  ├─ build_pipeline(X_sub, "lightgbm", params, seed)
  ├─ cross_val_score(pipeline, X_sub, y, cv=StratifiedKFold(5), scoring=BA)
  ├─ valor = mean(scores) − 0.01·(|s|/30)
  └─ cache + history + best_solution
```

---

---

## 6. API dos módulos

Referência rápida do que cada módulo expõe.

### `budget.py`

```python
class BudgetExhausted(Exception): ...

class Budget:
    Budget(max_evaluations: int)
    max_evaluations, used, cache_hits          # contadores
    remaining, exhausted, cache_hit_rate       # derivados
    spend(n: int = 1) -> None                  # levanta BudgetExhausted sem saldo
    register_cache_hit() -> None
    to_dict() -> dict
```

`spend()` verifica o saldo **antes** de debitar, então o teto nunca é
ultrapassado. `BudgetExhausted` é capturada exclusivamente em
`Optimizer.run()`.

### `modeling.py`

```python
apply_mask(X, mask) -> pd.DataFrame          # colunas ativas, nomes preservados
build_preprocessor(X) -> ColumnTransformer   # num: mediana+scaler; cat: moda+ordinal
build_estimator(model_name, params, seed)    # RF / XGBClassifier / LGBMClassifier
build_pipeline(X, model_name, params, seed) -> Pipeline
```

O pré-processador faz parte do `Pipeline` **de propósito**: ajustá-lo fora da
validação cruzada vazaria estatísticas dos folds de validação para o treino —
uma forma sutil de leakage.

`EVOFOREST_N_JOBS` (default `1`) controla as threads. Ver §9.7.

### `data.py`

```python
@dataclass Dataset:
    name, X, y, source, openml_id, class_names
    n_samples, n_features, n_classes, imbalance_ratio    # properties
    summary() -> dict          # vai inteiro para o JSON de resultado

@dataclass Split: X_train, y_train, X_test, y_test, test_size, seed

load_sklearn(name)                    # breast_cancer, wine, digits
load_openml(name, data_id=None)       # arquivo local tem PRECEDENCIA
load_arff(caminho, name, target=None, openml_id=None)
find_local_arff(name, data_id)        # datasets/<name>/*-<data_id>.arff
subsample(dataset, max_samples, seed) # ESTRATIFICADO
make_split(dataset, seed, test_size=0.2)   # 80/20 estratificado
```

`load_openml` procura primeiro um ARFF local em
`datasets/<name>/*-<data_id>.arff` (raiz configurável por
`EVOFOREST_DATASETS_DIR`). Existindo, carrega de disco e **não faz requisição
de rede**; o `openml_id` continua registrado no `Dataset`, então a proveniência
não muda. Ver §10.

`load_arff` falha alto em ARFF sem `@data`, sem linhas de dados ou com `target`
inexistente — os três sintomas de arquivo truncado. Atributos nominais viram
`Categorical`, como faz o `fetch_openml`: `modeling.column_types` decide o
pré-processamento pelo dtype, e um nominal lido como inteiro seria escalado
como número.

O rótulo é sempre codificado para inteiros `0..C−1`. Sem isso o XGBoost recusa
alvos categóricos como os de `credit-g` (`good`/`bad`), e o comportamento
passaria a depender da base.

### `catalog.py`

```python
@dataclass(frozen=True)
class Entry:
    name, source, openml_id, max_samples, role, expected

load_catalog(config_path=None) -> dict[str, Entry]   # {} se o YAML nao existir
load_protocol(config_path=None) -> dict              # budget, seeds, alpha, mode
resolve(name, openml_id=None, config_path=None) -> Entry
    # precedencia: openml_id explicito > catalogo > base do scikit-learn
    # nome desconhecido sem ID: KeyError com a lista do que existe
```

### `tuning.py`

```python
GRID, DEFAULTS, SUBSTANTIVE, GA_SHARE_RANGE        # constantes da derivacao

@dataclass(frozen=True)
class Config:
    n_cycles, ga_population, ga_generations, pso_particles, pso_iterations
    .ga_per_cycle / .pso_per_cycle / .per_cycle
    .nominal        # 1 + n_cycles * per_cycle
    .ga_share       # fatia do ciclo gasta no GA
    .cache_floor    # cache hits garantidos
    .min_usage      # consumo no pior caso
    .as_dict() / .as_json() / .label()

nominal_cost(params: dict) -> int
feasible(budget, substantive=True, ga_share_range=(0.40, 0.70)) -> list[Config]
recommend(budget) -> Config          # o que `evoforest run` usa sem flags
is_substantive(config) -> bool       # as duas fases tem tamanho de trabalho?
families(candidates) -> dict[str, list[Config]]
```

Nenhuma dessas funções treina nada: é aritmética sobre a estrutura de laço do
otimizador.

### `optimizers/base.py`

```python
@dataclass Result:
    best_fitness, best_mask, best_h, evaluations_used, cache_hits, extra

class Optimizer:
    name                                  # atributo de classe
    Optimizer(fitness, seed)              # self.rng = default_rng(seed)
    run() -> Result                       # captura BudgetExhausted; devolve global best
    _search() -> None                     # abstrato
    _result() -> Result
    all_features() -> np.ndarray
    random_mask(p_active=0.5) -> np.ndarray   # garante ≥1 variável ativa
```

Toda aleatoriedade sai de `self.rng`. Nada usa `np.random` global — isso
quebraria a reprodutibilidade prometida por `--seed`.

### `optimizers/__init__.py`

```python
REGISTRY = {"default", "grid_search", "random_search",
            "sequential_fs_hpo", "ga_pso"}   # → classes
```

`random_search_joint` **não** aparece: não é uma classe distinta, é o mesmo
`RandomSearch` com `optimize_features=True`. Manter uma classe só, ligada por
uma flag, é o que garante que as duas linhas da tabela de ablação difiram em
exatamente **um** fator. ``evoforest benchmark`` traduz o rótulo para a flag.

### ``evoforest analyze``

```python
load_results(dir) -> pd.DataFrame     # uma linha por execução (dados BRUTOS)
evaluations_to_95pct(history) -> int | None
aggregate(raw, metric) -> pd.DataFrame        # base × método, sementes na média
ablation_report(raw) -> pd.DataFrame
friedman(table) -> dict                       # bloco = base
critical_difference(k, n, alpha) -> float
nemenyi(friedman_result, alpha) -> dict
holm(p_values, alpha) -> list[dict]
wilcoxon_holm(table, alpha) -> dict
plot_convergence(results_dir, out_dir) -> list[Path]
plot_cd_diagram(nemenyi_result, out_path) -> Path | None
```

Nenhuma dessas funções treina modelo: elas só leem os JSON já produzidos.

---

---

## 7. Testes

**50 testes**, em três arquivos.

```bash
pytest -q -m "not slow"   # 44 testes
pytest -q -m slow         #  6 testes
pytest -q                 # 50 testes
```

A separação é deliberada: a suíte padrão não executa experimentos. Nenhum teste
roda as 10 bases.

| Arquivo | Testes | O que cobre |
|---|---:|---|
| `test_core.py` | 17 | infraestrutura: orçamento, cache, decode, fitness, espaço CASH |
| `test_hybrid.py` | 20 | invariantes do motor GA+PSO |
| `test_datasets_locais.py` | 13 | leitura de ARFF local e repasse da parametrização pelo lote |

### `tests/test_core.py` — infraestrutura (17 testes)

| Teste | Verifica |
|---|---|
| `test_budget_conta_e_esgota` | contagem e `BudgetExhausted` |
| `test_cache_hit_nao_consome_orcamento` | avaliação idêntica → `used == 1`, `cache_hits == 1` |
| `test_decode_respeita_limites` | `u=0`→low, `u=1`→high, inclusive log-uniforme |
| `test_decode_fora_do_intervalo_e_clipado` | decode não quebra com `u = −5` ou `9` |
| `test_mascara_vazia_retorna_pior_valor_sem_gastar_orcamento` | `−1.0` e `used == 0` |
| `test_penalizacao_favorece_solucao_enxuta_em_caso_de_empate` | α desempata a favor da solução enxuta |
| `test_random_search_respeita_orcamento` | gasta exatamente o orçamento |
| **`test_holdout_nunca_vaza_para_o_fitness`** | `FitnessFunction` não tem `X_test`/`y_test` |
| **`test_selecao_descarta_variaveis_de_ruido`** 🐢 | ver abaixo |
| `test_cash_cobre_os_tres_modelos_uniformemente` | 900 sorteios, cada modelo > 200 |
| **`test_cash_dimensoes_ativas_excluem_o_gene_de_modelo`** | `0 ∉ active_dims` |
| `test_cash_center_e_deterministico_e_escolhe_o_primeiro_modelo` | `center()` → `models[0]` |
| `test_grid_search_recusa_grade_unica_em_espaco_hierarquico` | `CASHSpace.grid()` levanta `NotImplementedError` |
| `test_baseline_sequencial_congela_a_mascara_apos_a_fase_1` | máscara final == a da fase 1 |
| `test_folds_adaptativos` | 5 folds em base pequena, 3 em base > 5.000 |

### `tests/test_hybrid.py` — invariantes do motor (20 testes)

Verificam **invariantes do algoritmo**, não desempenho. Um otimizador pode
rodar sem erro e ainda assim violar o protocolo: gastar mais orçamento do que
recebeu, mover o gene de modelo dentro do PSO, ou devolver a última solução em
vez da melhor.

| # | Teste | Verifica |
|---|---|---|
| 1 | `mascara_submetida_nunca_e_vazia` | nenhuma máscara vazia chega à aptidão numa execução real |
| 1b | `repair_ativa_ao_menos_uma_variavel` | o reparo em si |
| 2 | `gene_de_modelo_sempre_decodifica_...` | todo `h` submetido decodifica para um modelo válido |
| 2b | `mutacao_do_gene_e_discreta_e_troca_de_modelo` | 30 mutações por modelo: sempre outro modelo, sempre no centro da faixa |
| 3 | `pso_mantem_posicoes_em_zero_um` | clip: `0 ≤ h ≤ 1` em toda submissão |
| 4 | `pso_nao_toca_gene_de_modelo_nem_dimensoes_inativas` | com RF (k=6 < K=7): `h[0]` e a dim inativa intactos |
| 4b | `ga_nao_toca_os_hiperparametros_continuos` | espelho: `h[1:]` congelado na fase GA |
| 5 | `nunca_ultrapassa_o_orcamento` | orçamentos 5, 17 e 50 |
| 5b | `orcamento_apertado_ainda_devolve_resultado_valido` | esgotar na 1ª geração é caso normal |
| 6 | `reavaliacao_do_elite_vira_cache_hit` | elitismo não consome orçamento |
| 7 | `holdout_nao_e_consultado_durante_a_busca` | 0 chamadas durante a busca, 1 depois |
| 8 | `mesma_seed_produz_o_mesmo_resultado` | fitness, máscara, `h` e avaliações idênticos |
| 8b | `seeds_diferentes_produzem_trajetorias_diferentes` | contraprova: o teste 8 não é vácuo |
| 9 | `melhor_fitness_e_monotonicamente_nao_decrescente` | `best_so_far` nunca cai |
| 9b | `resultado_e_o_global_best_e_nao_a_ultima_solucao` | |
| 10 | `execucao_real_em_breast_cancer` 🐢 | ponta a ponta, incluindo holdout |
| — | `ciclo_alterna_ga_e_pso_e_registra_cycle_log` 🐢 | ≥2 ciclos, campos do log, PSO ≥ GA |
| — | `warm_start_carrega_a_solucao_entre_as_fases` 🐢 | 1ª submissão de cada fase = solução anterior |

O teste 8b existe porque o teste 8 sozinho passaria trivialmente se a semente
não estivesse sendo usada.

### `tests/test_datasets_locais.py` — base local e blindagem (13 testes)

Escritos depois que a `credit-card-fraud` passou a ser carregada de arquivo
local (§10) e que o lote passou a repassar a parametrização do `ga_pso` (§11).
Cobrem dois pontos onde um erro silencioso custaria horas de CPU.

| Teste | Verifica |
|---|---|
| `arff_le_atributos_tipos_e_alvo` | cabeçalho ARFF nas três formas de aspas que o OpenML emite |
| `arff_nominal_vira_categorical_e_nao_numero` | nominal lido como `Categorical`, não como inteiro — senão o pré-processamento trata categoria como número |
| `arff_interrogacao_vira_nan` | `?` do ARFF vira `NaN` |
| `arff_alvo_explicito_e_respeitado` | `target` informado tem precedência sobre "último atributo" |
| `arff_alvo_inexistente_falha_alto` | alvo errado levanta `KeyError`, não troca de coluna em silêncio |
| **`arff_truncado_falha_alto`** | download parcial levanta erro em vez de carregar menos linhas |
| `arff_sem_linhas_de_dados_falha_alto` | `@data` vazio |
| `find_local_arff_prefere_o_id_pedido` | convenção `*-<openml_id>.arff` tem precedência |
| **`creditcard_local_confere_com_o_declarado`** 🐢 | forma e alvo do arquivo contra o `expected` do YAML |
| `creditcard_local_percorre_o_pipeline` 🐢 | carga → split → fitness → holdout na base local |
| **`benchmark_monta_comando_com_optimizer_params`** | o lote **repassa** a parametrização calibrada ao runner |
| `config_efetiva_do_ga_pso_vai_para_o_resultado` | o JSON grava o que o otimizador usou, não o que veio da CLI |
| `nominal_cost_bate_com_a_formula_da_calibracao` | a fórmula do lote e a do otimizador não divergem |

Os três em negrito existem por causa de falhas reais: um ARFF truncado que
carregava sem erro, e um lote que rodava o `ga_pso` com os defaults (526
submissões) achando que usava a configuração calibrada.

### O teste mais importante

`test_selecao_descarta_variaveis_de_ruido` (🐢) é o único que verifica se a
seleção de variáveis **realmente funciona**, e não apenas se o código roda:

```
1. injeta 20 colunas de ruído puro N(0,1) no Breast Cancer (30 reais + 20 ruído)
2. roda RandomSearch conjunto com 60 avaliações e α = 0.02
3. exige:  sinal_selecionado/30  >  ruido_selecionado/20
```

Se ele falhar, a seleção não está discriminando — por mais que o pipeline
inteiro rode sem exceções.

---

---

## 8. Glossário

| Termo | Significado |
|---|---|
| **AutoML** | automação das etapas de construção de um modelo de ML |
| **CASH** | *Combined Algorithm Selection and Hyperparameter optimization* — escolher algoritmo **e** hiperparâmetros num único problema |
| **Espaço hierárquico / condicional** | espaço em que os hiperparâmetros disponíveis dependem do algoritmo escolhido |
| **Dimensão inativa** | posição do vetor `h` que existe mas não afeta o modelo treinado (neutralidade genética) |
| **Gene de modelo** | `h[0]`; valor em `[0,1]` que seleciona RF, XGBoost ou LightGBM |
| **Máscara (`s`)** | vetor binário de comprimento `d`; `s[i]=1` → variável `i` ativa |
| **BA** | *balanced accuracy* — média dos recalls por classe; robusta a desbalanceamento |
| **HPO** | *Hyperparameter Optimization* |
| **FS** | *Feature Selection* |
| **GA** | Algoritmo Genético — população, torneio, crossover, mutação; **espaços discretos** |
| **PSO** | *Particle Swarm Optimization* — partículas com posição/velocidade, `pbest`/`gbest`; **espaços contínuos** |
| **Warm start** | iniciar uma fase a partir do melhor resultado da fase anterior |
| **Elitismo** | preservar a melhor solução já encontrada, garantindo curva não decrescente |
| **Orçamento** | nº máximo de avaliações da função objetivo; moeda comum entre os métodos |
| **Holdout** | partição de teste, tocada uma única vez ao final |
| **Ablação** | desenho experimental que remove um fator por vez para isolar sua contribuição |
| **Friedman / Nemenyi** | teste não paramétrico para comparar vários métodos em várias bases + pós-hoc |
| **Diagrama de CD** | *Critical Difference* — gráfico de ranks médios com barra de diferença crítica |

---

## 9. Decisões de implementação

Cada item é uma escolha
que poderia ter sido feita de outro modo, com o motivo de não ter sido.

### 9.1 Clip do PSO — obrigatório

```python
positions[:, dims] = np.clip(positions[:, dims] + velocities[:, dims], 0.0, 1.0)
```

O espaço de busca é o hipercubo unitário. Sem o clip, as partículas escapam de
`[0,1]` e `Param.decode` — que clipa internamente — satura nos extremos:
dezenas de posições distintas passam a decodificar para a **mesma**
configuração de fronteira. O cache absorve o custo em avaliações, mas o enxame
perde diversidade útil e a busca estagna na borda do espaço.

É um bug fácil de reproduzir (basta remover a chamada) e rende um parágrafo
honesto sobre desafios de implementação.

### 9.2 Reparo de máscara vazia, e não aptidão mínima

Toda máscara passa por `repair()` **antes** de entrar na população:

```python
def repair(self, mask):
    if not mask.any():
        mask[self.rng.integers(len(mask))] = True
    return mask
```

A alternativa seria atribuir `WORST_FITNESS = −1`. Ela é pior por duas razões:
o indivíduo continua ocupando um slot da população sem produzir informação
(uma máscara vazia sequer chega a treinar um modelo), e a pressão seletiva
fica distorcida por indivíduos que nunca poderiam ser soluções.

O mesmo reparo foi aplicado em `Optimizer.random_mask`. Em bases de baixa
dimensionalidade a vacuidade **não é rara**: com `d = 5` (`phoneme`), uma
máscara em 32 sai vazia. Sem o reparo, a distribuição de máscaras do Random
Search conjunto seria silenciosamente diferente entre bases.

### 9.3 Responsabilidade do gene de modelo

O gene pertence ao **GA**. O argumento metodológico está em §2.3; o que
importa aqui é que a implementação o garante **por construção**, não por
convenção:

- `CASHSpace.active_dims()` exclui o índice 0;
- `_run_pso` só escreve nas colunas de `dims` — as demais são copiadas de
  `seed_h` e nunca tocadas.

Logo a fase de PSO é *incapaz* de trocar de modelo, mesmo que alguém altere os
parâmetros do enxame. Dois testes verificam o invariante.

A **mutação do gene é discreta**: salta sempre para um modelo *diferente*, no
*centro* da faixa dele (`gene_for_model`). Uma perturbação gaussiana em `[0,1]`
cairia de volta na mesma faixa quase sempre, e a taxa efetiva de troca de
modelo seria muito menor que o `model_mutation_rate` declarado — um viés
silencioso contra a seleção de algoritmo.

### 9.4 Warm start

O indivíduo 0 do GA e a partícula 0 do PSO **são** a melhor solução da fase
anterior, sem perturbação. Sem isso, cada fase recomeçaria do zero e o PSO
desfaria o trabalho do GA a cada ciclo.

### 9.5 Elitismo global em três níveis

```
gbest        melhor da fase de PSO corrente
elite do GA  melhor da população, passa intacto entre gerações
global_best  melhor par (s,h) desde o início — mantido pela FitnessFunction
```

O `global_best` vive na própria `FitnessFunction` (`best_fitness` /
`best_solution`). Como **toda** avaliação passa por lá, nenhuma fase pode
destruí-lo, nem mesmo se terminar num ponto pior. É ele que o ciclo recarrega
ao final de cada iteração e que `Optimizer._result()` devolve.

**O resultado da execução é o `global_best`, nunca a última solução
produzida.** Um teste verifica que a série `best_so_far` é monotonicamente não
decrescente.

### 9.6 Contagem de avaliações

Uma avaliação = uma chamada da aptidão que resulta em treinamento efetivo,
ainda que envolva 5 folds de CV. Não consomem orçamento:

- **cache hit** — a configuração já foi treinada;
- **máscara vazia** — rejeitada antes de chegar ao estimador.

`BudgetExhausted` é capturada **exclusivamente** em `Optimizer.run()`. Isso
permite encerrar no meio de uma geração do GA ou de uma iteração do PSO sem
ultrapassar o teto — e é o que garante que nenhum método rode "só mais uma
geração". Verificado com orçamentos 5, 17 e 50.

### 9.7 Cache

Chave: `(tuple(mask), tuple(round(h, 4)))`. A precisão de 4 casas existe porque
duas partículas do PSO a 1e-9 de distância produzem o mesmo modelo; tratá-las
como distintas só desperdiçaria orçamento.

O cache não é uma otimização opcional: o elitismo do GA reavalia o elite a cada
geração, e sem cache isso consumiria orçamento real sem treinar nada de novo.
Medido em `breast_cancer`/`--budget 300`: **20 cache hits (6,25%)**. A taxa vai
para o JSON (`budget.cache_hit_rate`).

### 9.8 Determinismo e paralelismo

`EVOFOREST_N_JOBS` (default **1**). Com uma thread os três estimadores são
bit-a-bit reprodutíveis dada a semente. Valores maiores aceleram, mas LightGBM
e XGBoost podem introduzir não-determinismo de ponto flutuante na construção
paralela de histogramas. Como a prioridade declarada do projeto é
*correção > reprodutibilidade > desempenho*, o default é 1.

Toda aleatoriedade do otimizador sai de `self.rng = default_rng(seed)`. Nada
usa `np.random` global.

### 9.9 Orçamento das fases — configuração calibrada

**Os defaults do `ga_pso` não cabem no orçamento do protocolo.** Custo nominal
`1 + 5·(60 + 45) = 526` submissões contra 300 avaliações: a execução é cortada
no meio do quarto ciclo (3 de 5 completam).

**Configuração fixada para os experimentos** — calibração completa em
`evoforest calibrate`:

```bash
--optimizer-params '{"n_cycles":4,"ga_population":14,"ga_generations":3,"pso_particles":8,"pso_iterations":4}'
```

Nominal `1 + 4·(42 + 32) = 297 ≤ 300`, repartição GA/PSO 57% (idêntica à dos
defaults). Verificada em quatro bases, `d` de 5 a 64: **4/4 ciclos, término
natural, ambas as fases melhorando o global best** em todas.

#### Restrições estruturais lidas do código

Não são preferências — decorrem da estrutura de laço:

| Restrição | Se violada |
|---|---|
| `ga_generations ≥ 2` | `_run_ga` sai quando `generation == ga_generations − 1`; com 1 geração não há torneio, crossover nem mutação — o GA vira amostragem aleatória de máscaras |
| `pso_iterations ≥ 2` | `_run_pso` sai quando `iteration == pso_iterations − 1`; com 1 iteração não há atualização de velocidade — o PSO vira amostragem aleatória |
| `n_cycles ≥ 2` | com 1 ciclo o GA nunca reconsidera a máscara à luz dos hiperparâmetros que o PSO encontrou |

Com `pso_iterations = k` o enxame executa **k − 1 passos de movimento** — é esse
número, e não o tamanho do enxame, que determina se a fase se comporta como PSO.
Por isso 8 partículas × 4 iterações foi preferido a 10 × 3.

#### Por que quatro ciclos

Exigindo população ≥ 12 em ≥ 3 gerações **e** enxame ≥ 10 em ≥ 3 iterações, o
custo mínimo por ciclo é `12·3 + 10·3 = 66`:

```
5 ciclos → 1 + 5·66 = 331 > 300   inviável
4 ciclos → 1 + 4·66 = 265 ≤ 300   viável
```

Quatro é o **máximo de alternâncias que ainda comporta fases não degeneradas**
dentro do orçamento. `evoforest calibrate` reproduz a derivação e
varre o espaço de configurações admissíveis.

#### Ociosidade de orçamento

Como cache hits não consomem orçamento, `nominal ≤ 300` garante término natural
mas deixa avaliações sem uso:

Medido nas 30 execuções de `ga_pso` do experimento final (média das 3
sementes):

| Base | d | Usado | Cache | Ocioso |
|---|---:|---:|---:|---:|
| blood-transfusion-service-center | 4 | 201 | 96 | 99 (33%) |
| phoneme | 5 | 230 | 67 | 70 (23%) |
| adult | 14 | 266 | 31 | 34 (11%) |
| qsar-biodeg | 41 | 270 | 27 | 30 (10%) |
| climate-model-simulation-crashes | 18 | 272 | 25 | 28 (9%) |
| credit-card-fraud | 30 | 272 | 25 | 28 (9%) |
| credit-g | 20 | 272 | 25 | 28 (9%) |
| spambase | 57 | 272 | 25 | 28 (9%) |
| breast_cancer | 30 | 273 | 24 | 27 (9%) |
| kc1 | 21 | 273 | 24 | 27 (9%) |
| **média** | | **260** | **37** | **40 (13%)** |

A ociosidade é maior justamente nas bases de menor dimensionalidade: com d = 4
e d = 5, o espaço de máscaras tem 16 e 32 pontos, e o GA reencontra máscaras já
avaliadas. Nas demais o piso teórico de cache hits (`n_cycles ×
(ga_generations + 1)` = 16) explica quase tudo, e as colisões aleatórias somam
pouco.

**Isso é conservador contra o método proposto**: ele treina menos modelos que
`random_search`, `sequential_fs_hpo` e `random_search_joint`, que consomem as
300. O número a reportar é `budget.used`, não o orçamento nominal.

**Os defaults do código não foram alterados** — a configuração entra por
`--optimizer-params` e fica gravada em cada JSON (`optimizer_params`).

### 9.10 Estrutura dos resultados

O JSON de cada execução usa os nomes que já existiam no projeto. Mapeamento
para os conceitos pedidos na especificação:

| Conceito | Onde está no JSON |
|---|---|
| dataset | `dataset` (dict: nome, fonte, id, amostras, atributos, classes, desbalanceamento) |
| método | `optimizer` |
| modo de modelo | `model` (`cash` ou nome do algoritmo) |
| parametrização do método | `optimizer_params` |
| semente | `seed` |
| orçamento / avaliações / cache | `budget.{max_evaluations, used, cache_hits, cache_hit_rate}` |
| melhor fitness | `holdout.cv_fitness` |
| melhor modelo | `holdout.selected_model` |
| melhores hiperparâmetros | `holdout.best_params` |
| variáveis selecionadas | `holdout.selected_features`, `holdout.n_features_selected` |
| métricas de holdout | `holdout.metrics` |
| histórico de avaliações | `history` |
| **curva de convergência** | `history[i].best_so_far` vs. `history[i].evaluation` |
| tempo | `elapsed_seconds` |
| ciclos GA/PSO | `optimizer_extra.cycles` |

A curva de convergência **não** é armazenada separadamente: ela já é o par
`(evaluation, best_so_far)` do histórico. Duplicá-la criaria dois formatos para
o mesmo conceito, com risco de divergirem.

---



---

---

## 10. Base local (ARFF)

### Por que

`credit-card-fraud` é o OpenML **1597** (`creditcard`), 150,8 MB. O download
pelo `fetch_openml` **trunca de forma reprodutível em ~25 MB** nesta rede —
verificado em nove tentativas com conferência de md5, tanto para o id 1597
quanto para a alternativa 42397. As outras nove bases, todas abaixo de 10 MB,
baixam sem problema.

### O que muda no protocolo

**Nada.** Mesma base, mesmo ID, mesmos 30 preditores, 284.807 instâncias, 492
fraudes. O arquivo é **byte a byte idêntico** ao do OpenML:

| | |
|---|---|
| Arquivo | `datasets/credit-card-fraud/creditcard-1597.arff` |
| Tamanho | 150.829.308 bytes |
| md5 | `178bcf9bb1f31a3dfe12d0e577884add` — o mesmo que o OpenML declara |
| Alvo | `Class` (`default_target_attribute` do OpenML) |

### Como o pipeline o encontra

```
load_openml(name, data_id)
  ├─ existe datasets/<name>/*-<data_id>.arff ?
  │    └─ SIM ─▶ load_arff(...)            [disco, sem rede]
  └─ NÃO ─▶ fetch_openml(data_id=...)      [comportamento anterior]
```

Convenção, não configuração: o ID no nome do arquivo torna a proveniência
visível no próprio sistema de arquivos, de modo que trocar a base por engano
exige renomear o arquivo. A raiz é configurável por `EVOFOREST_DATASETS_DIR`.

### Validação

`config/datasets.yaml` declara um bloco `expected` em **todas as dez bases**.
``evoforest datasets`` compara e **aborta** com `esperado / obtido / diferença`
se algo divergir — nunca corrige em silêncio.

```yaml
  - name: credit-card-fraud
    openml_id: 1597
    local_file: datasets/credit-card-fraud/creditcard-1597.arff
    target: Class
    expected:
      n_samples: 284807
      n_features: 30
      n_classes: 2
      minority_count: 492
```

⚠️ Um download truncado produz um ARFF que **ainda parece válido** e carregaria
um subconjunto das linhas sem erro algum. Por isso a conferência de md5 não é
opcional. Instruções em `datasets/README.md`.

### Versionamento

O arquivo bruto **não entra no Git** (`.gitignore`). O que torna a base
reproduzível é o par **ID + md5**, ambos versionados.

---

---

## 11. Blindagem da parametrização do GA+PSO

A parametrização do `ga_pso` nunca chega ao otimizador por acidente. Os
defaults da classe custam 526 submissões nominais e seriam truncados por um
orçamento de 300; por isso ela é **derivada e passada explicitamente**, e o
caminho inteiro é auditável.

### Fluxo auditado

```
tuning.recommend(budget)          # ou --optimizer-params / --ga-pso-params
  → cli/run.py: resolve_optimizer_params() → (params, origem)
    → AlternatingGAPSO(fitness, seed, **params)
      → self.n_cycles, self.ga_population, ...
        → result.extra["config"]  (a configuração EFETIVA)
```

Não há ponto de descarte ou substituição por defaults, e a `origem` acompanha o
resultado em `optimizer_params_origin`.

### Quatro proteções

| Quando | O quê |
|---|---|
| Antes de executar | registra no log `4c x (GA 14x3 + PSO 8x4)` e o custo nominal |
| Antes de executar | **avisa** se o nominal exceder o orçamento (`run`) ou **aborta com código 2** (`benchmark`) |
| Antes de executar | **avisa** se o orçamento for apertado demais para fases substantivas |
| Depois de cada execução | o lote lê a configuração **efetiva** do JSON e lista divergências |

### Configuração efetiva no resultado

`optimizer_extra.config` registra o que o otimizador **de fato usou**, mais
`nominal_cost`, `budget` e `cycles_completed`. Isso é diferente de
`optimizer_params`, que guarda o que foi **pedido**. Para um experimento que
roda por horas, a configuração efetiva precisa estar no dado bruto, não na
memória de quem disparou o lote.
