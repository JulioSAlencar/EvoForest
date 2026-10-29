# EvoForest

AutoML que trata **seleção de algoritmo**, **seleção de variáveis** e **ajuste
de hiperparâmetros** como um único problema de otimização, resolvido por um
esquema alternado entre Algoritmo Genético e Particle Swarm Optimization sob
orçamento fixo de avaliações.

Você aponta para os seus dados; ele devolve um modelo treinado, o subconjunto
de variáveis que usou e quanto isso vale num conjunto de teste que a busca
nunca viu.

```bash
pip install -e .
evoforest run --csv meus_dados.csv --target classe --export-model modelo.joblib
```

```
  base            meus_dados  (178 amostras, 13 variaveis, 3 classes)
  algoritmo       xgboost
  variaveis       8/13 selecionadas
  fitness (CV)    0.9883
  holdout         acuracia balanceada 0.9667  |  F1 macro 0.9710
  orcamento       265/300 avaliacoes  (32 cache hits)
  ciclos GA/PSO   4 completos
  tempo           83.8s
  resultado       results/meus_dados__cash__ga_pso__seed0.json
  modelo          modelo.joblib
```

---

## Instalação

Requer Python 3.10 ou mais novo.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis,dev]"    # 'analysis' só é preciso para `evoforest analyze`
pytest -q -m "not slow"             # 44 passed — confirma que o ambiente está correto
```

Sem instalar, tudo funciona igual com `python -m evoforest` no lugar de
`evoforest`.

## Uso

### Nos seus dados

```bash
evoforest run --csv vendas.csv --target churn
```

O separador é detectado sozinho (vírgula, ponto-e-vírgula ou tabulação). Sem
`--target`, a última coluna é tomada como rótulo. Colunas de texto e valores
faltantes não precisam de preparo: o pré-processamento é ajustado **dentro** de
cada partição da validação cruzada, que é o único lugar onde isso pode ser
feito sem vazar informação do conjunto de validação para o de treino.

O rótulo pode ser texto (`sim`/`não`, `good`/`bad`): ele é codificado
internamente e os nomes originais voltam no modelo exportado.

### Levando o modelo embora

```bash
evoforest run --csv vendas.csv --target churn --export-model modelo.joblib
```

```python
import joblib, pandas as pd

m = joblib.load("modelo.joblib")
novos = pd.read_csv("novos_clientes.csv")
pred = m["pipeline"].predict(novos[m["selected_features"]])
print([m["class_names"][i] for i in pred])
```

O arquivo guarda o pipeline treinado, as variáveis selecionadas, os nomes das
classes, o algoritmo e os hiperparâmetros escolhidos, e as métricas medidas no
holdout — o bastante para usar o modelo sem ter o projeto por perto.

### Numa base do catálogo ou do OpenML

```bash
evoforest datasets                              # o que --dataset aceita
evoforest run --dataset breast_cancer           # base embutida, não precisa de rede
evoforest run --dataset credit-g --budget 300
evoforest run --openml-id 40994                 # qualquer base do OpenML, por ID
```

## Os comandos

| Comando | Para quê |
|---|---|
| `evoforest run` | uma execução: otimiza e devolve um modelo |
| `evoforest benchmark` | lote de execuções, para **comparar** métodos |
| `evoforest analyze` | Friedman + Nemenyi + Wilcoxon-Holm + curvas + diagrama de CD |
| `evoforest summary` | `resumo.html` + `resumo.csv`: algoritmo, hiperparâmetros e variáveis de cada execução |
| `evoforest datasets` | catálogo de bases; `--verify` confere os IDs contra o OpenML |
| `evoforest calibrate` | que parametrização do GA+PSO cabe num orçamento |

`evoforest <comando> --help` descreve as flags de cada um.

### O orçamento é a única coisa que você precisa escolher

`--budget` é o número de modelos que a busca pode treinar. É a moeda comum que
torna a comparação entre métodos justa, e é o que decide quanto tempo a
execução leva. O default é 300.

A parametrização interna do GA+PSO **é derivada do orçamento**, não fixada:

```bash
evoforest calibrate --budget 300
# RECOMENDADA para 300 avaliacoes: 4c x (GA 14x3 + PSO 8x4)
#   nominal 297 | uso minimo 281 | GA 57% do ciclo
```

Isso existe por um motivo concreto. Os defaults da classe custam 526 avaliações;
sob um orçamento de 300 a busca seria interrompida no meio do terceiro ciclo, e
o método executado não seria o método descrito. Derivar do orçamento garante
que todos os ciclos completem — e a configuração usada vai para o log e para o
JSON de resultado, então nunca é uma escolha escondida.

### Comparando com os baselines

```bash
evoforest run --dataset breast_cancer --optimizer random_search --joint
evoforest benchmark --datasets breast_cancer,credit-g --seeds 0,1,2
evoforest analyze --results-dir results --out-dir analysis
```

| Método | Conjunto? | Adaptativo? | O que ele elimina como explicação |
|---|:---:|:---:|---|
| `default` | não | não | "o ganho é da base, não da busca" |
| `grid_search` | não | não | "a grade manual daria o mesmo" |
| `random_search` | não | não | "qualquer busca com 300 avaliações chegaria lá" |
| `sequential_fs_hpo` | não | parcial | "bastaria selecionar antes e ajustar depois" |
| `random_search --joint` | **sim** | não | "o ganho é de otimizar junto, não de adaptar" |
| `ga_pso` | **sim** | **sim** | — o método proposto |

Comparar as linhas 5 e 3 isola o efeito de ser **conjunto**; comparar 6 e 5
isola o efeito de ser **adaptativo**.

## Como funciona, em um parágrafo

Uma solução é o par `(máscara binária de variáveis, vetor de hiperparâmetros)`.
O GA evolui o que é **discreto** — quais variáveis entram e qual dos três
algoritmos (Random Forest, XGBoost, LightGBM) é usado; o PSO ajusta o que é
**contínuo** — os hiperparâmetros do algoritmo escolhido, normalizados em
`[0,1]`. As duas fases se alternam por vários ciclos, cada uma partindo do
melhor ponto que a outra encontrou. A aptidão é a acurácia balanceada em
validação cruzada sobre o treino, menos uma penalização pequena pelo número de
variáveis ativas; o conjunto de teste é tocado uma única vez, no fim.

O detalhamento — por que o gene de algoritmo pertence ao GA e não ao PSO, por
que o holdout é intocável, como o orçamento é contabilizado — está em
[`docs/COMO_FUNCIONA.md`](docs/COMO_FUNCIONA.md).

## Documentação

| Se você quer… | Leia |
|---|---|
| rodar, passo a passo | [`docs/USO.md`](docs/USO.md) |
| entender o método | [`docs/COMO_FUNCIONA.md`](docs/COMO_FUNCIONA.md) |
| referência técnica, arquivo por arquivo | [`docs/REFERENCIA.md`](docs/REFERENCIA.md) |
| ver o benchmark já executado | [`paper/`](paper/README.md) |

## Estrutura

```
EvoForest/
├── src/evoforest/          a biblioteca
│   ├── budget.py             contador de avaliações — torna a comparação justa
│   ├── search_spaces.py      espaços de busca, codificados em [0,1]^k
│   ├── modeling.py           pipeline de pré-processamento + estimador
│   ├── fitness.py            função de aptidão, cache e avaliação de holdout
│   ├── data.py               carregadores (CSV, OpenML, ARFF) e particionamento
│   ├── catalog.py            resolve nome de base → como carregá-la
│   ├── tuning.py             deriva a parametrização do GA+PSO do orçamento
│   ├── optimizers/
│   │   ├── base.py             interface comum (orçamento, elitismo global)
│   │   ├── baselines.py        default, Grid, Random, sequencial FS→HPO
│   │   └── hybrid.py           ciclo alternado GA+PSO ← o método proposto
│   └── cli/                  um módulo por subcomando
│
├── config/datasets.yaml    catálogo de bases + protocolo experimental
├── tests/                  50 testes (44 rápidos, 6 lentos)
├── datasets/               bases baixadas à mão (não versionadas)
├── docs/                   documentação
└── paper/                  o benchmark executado: 180 JSON, tabelas e figuras
```

## Reprodutibilidade

Uma semente global (`--seed`) alimenta todo componente que sorteia números. Os
IDs das bases do catálogo estão fixados e verificáveis contra a API do OpenML
(`evoforest datasets --verify`). A parametrização **efetiva** do otimizador e o
histórico completo de avaliações são gravados em cada JSON de resultado.

O número de threads dos estimadores é controlado por `EVOFOREST_N_JOBS`
(default `1`). Com 1 thread os três modelos são bit-a-bit reprodutíveis dada a
semente; valores maiores aceleram, mas LightGBM e XGBoost podem introduzir
não-determinismo de ponto flutuante na construção paralela de histogramas.

## Licença

MIT — ver [`LICENSE`](LICENSE).
