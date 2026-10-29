# Uso

Guia prático. Para o método, veja [`COMO_FUNCIONA.md`](COMO_FUNCIONA.md); para
a referência arquivo por arquivo, [`REFERENCIA.md`](REFERENCIA.md).

---

## 1. Instalar

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[analysis,dev]"
pytest -q -m "not slow"        # 44 passed — o ambiente está correto
```

Os extras são opcionais e separados de propósito:

| extra | traz | necessário para |
|---|---|---|
| (nenhum) | numpy, pandas, scikit-learn, xgboost, lightgbm, PyYAML, joblib | `run`, `benchmark`, `datasets`, `calibrate` |
| `analysis` | scipy, matplotlib | `evoforest analyze` |
| `dev` | pytest | rodar os testes |

Sem instalar nada, `python -m evoforest` funciona igual a `evoforest`.

### Se o `.venv` parar de funcionar depois de uma atualização do sistema

O ambiente virtual aponta para `/usr/bin/python3`. Quando a distribuição
atualiza o Python (3.13 → 3.14, por exemplo), os pacotes continuam em
`.venv/lib/python3.13/` e o interpretador passa a procurar em `python3.14/`:
tudo quebra com `ModuleNotFoundError: No module named 'numpy'`, mesmo com o
ambiente ativado.

Não é corrupção e não se perde nada. Recrie:

```bash
rm -rf .venv && python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[analysis,dev]"
```

---

## 2. Rodar nos seus dados

```bash
evoforest run --csv meus_dados.csv --target classe
```

| Flag | Default | Para quê |
|---|---|---|
| `--csv` | — | arquivo de dados; separador detectado sozinho |
| `--target` | última coluna | nome da coluna de rótulo |
| `--sep` | detectado | forçar o separador, ex.: `--sep ';'` |
| `--budget` | 300 | quantos modelos a busca pode treinar |
| `--seed` | 0 | semente global; mesma semente ⇒ mesmo resultado |
| `--export-model` | — | grava o modelo treinado em `.joblib` |
| `--results-dir` | `results/` | onde gravar o JSON da execução |
| `--no-json` | — | não gravar o JSON, só imprimir o resumo |

O que o seu CSV **não** precisa ter: colunas numéricas apenas, valores
preenchidos, rótulo codificado em número ou variáveis pré-selecionadas. Texto,
categorias e faltantes são tratados pelo pipeline, dentro de cada partição da
validação cruzada.

O que ele **precisa** ter: uma linha por observação, uma coluna de rótulo com
pelo menos duas classes distintas, e cada classe com amostras suficientes para
a validação cruzada estratificada (na prática, ao menos 5 exemplos por classe).

### Quanto tempo leva

O tempo é `--budget` × (custo de treinar um modelo na sua base). Numa base
pequena (centenas de linhas) são poucos minutos; em dezenas de milhares de
linhas, horas. Para estimar antes de se comprometer, rode com um orçamento
pequeno e multiplique:

```bash
evoforest run --csv meus_dados.csv --target classe --budget 60 --no-json
```

`EVOFOREST_N_JOBS=4` acelera o treino de cada modelo, ao custo do
determinismo bit-a-bit (LightGBM e XGBoost podem divergir no último dígito).

---

## 3. Rodar numa base do catálogo

```bash
evoforest datasets                     # lista o catálogo, sem tocar na rede
evoforest run --dataset breast_cancer  # embutida no scikit-learn
evoforest run --dataset credit-g       # baixada do OpenML pelo ID fixado
evoforest run --openml-id 40994        # qualquer base do OpenML
```

O catálogo é `config/datasets.yaml`. Cada base traz um bloco `expected` com
número de amostras, atributos e classes; `evoforest datasets --verify` carrega
cada base e **aborta** se o que veio divergir do que está declarado — uma base
que mudou de forma é uma base diferente, e trocá-la sem perceber invalidaria
qualquer comparação pareada.

### Base local (ARFF)

Bases grandes podem ser baixadas à mão e ficam em
`datasets/<nome>/<qualquer>-<id>.arff`. O carregador procura ali **primeiro** e,
achando, não faz nenhuma requisição de rede. Instruções e checagem de md5 em
[`../datasets/README.md`](../datasets/README.md).

---

## 4. Comparar métodos

Uma execução responde "que modelo eu levo embora?". Comparar métodos responde
"esta abordagem é melhor do que a alternativa?" — e exige rodar as
alternativas.

```bash
# um lote: uma base, os 6 métodos, 3 sementes
evoforest benchmark --datasets breast_cancer --seeds 0,1,2 --budget 300

# só dois métodos, no par que isola adaptatividade
evoforest benchmark --datasets breast_cancer,credit-g \
    --optimizers ga_pso,random_search_joint --seeds 0,1,2
```

O lote pula execuções cujo JSON já existe, então pode ser interrompido com
Ctrl-C e retomado com o mesmo comando. Antes de gastar CPU ele imprime o custo
nominal do `ga_pso` e **aborta** se não couber no orçamento; ao final, mede o
tempo real por avaliação e projeta o custo do experimento completo.

Comece pelo piloto:

```bash
evoforest benchmark --pilot     # breast_cancer, 1 semente, orçamento 60
```

---

## 5. Ler os resultados sem abrir JSON

Ao fim de todo `evoforest run` e `evoforest benchmark`, a pasta de resultados
ganha dois arquivos, refeitos a cada execução a partir de **todos** os JSON
que estiverem nela:

| Arquivo | O que é |
|---|---|
| `resumo.html` | abre no navegador: modelo de referência por base, comparação entre métodos, e — clicando na base — algoritmo, hiperparâmetros e variáveis de cada execução, mais a frequência com que cada variável foi escolhida |
| `resumo.csv` | a mesma informação, uma linha por execução, para planilha |

A execução de **referência** de cada base é a de maior fitness em validação
cruzada — o critério da busca. O holdout não participa da escolha.

Para gerar sobre resultados antigos (não treina nada, leva segundos):

```bash
evoforest summary --results-dir paper/results
```

`evoforest run --no-summary` pula a atualização.

## 6. Analisar os resultados estatisticamente

```bash
evoforest analyze --results-dir results --out-dir analysis
```

Lê os JSON e produz, **sem reexecutar nenhum modelo**:

| Arquivo | O que é |
|---|---|
| `execucoes_brutas.csv` | uma linha por execução |
| `ablacao.csv` | tabela de ablação por base |
| `matriz_<métrica>.csv` | bases × métodos, sementes agregadas pela média |
| `estatistica.json` | Friedman, Nemenyi e Wilcoxon-Holm completos |
| `convergencia_<base>.png` | curvas de convergência |
| `cd_<métrica>.png` | diagrama de Critical Difference |

Três cuidados embutidos, que é fácil errar à mão:

- **Friedman com bloco = base.** As sementes são agregadas pela média *dentro
  de cada base* antes do teste: N é o número de bases, não o de execuções. As
  três sementes de uma mesma base não são observações independentes.
- **Só bases completas entram.** Se `ga_pso` rodou em 10 bases e
  `random_search` em 3, o teste roda com 3 blocos. Não misture recortes
  diferentes na mesma pasta.
- **Orçamentos diferentes geram aviso.** A comparação entre métodos pressupõe
  orçamento igual para todos.

---

## 7. Ajustar a parametrização do GA+PSO

Por padrão ela é derivada do orçamento, e você não precisa pensar nisso. Para
ver o que será usado, ou escolher outra coisa:

```bash
evoforest calibrate --budget 300          # a recomendada e as alternativas
evoforest calibrate --budget 300 --json   # só o JSON, pronto para colar
```

```bash
evoforest run --dataset breast_cancer --budget 300 \
    --optimizer-params '{"n_cycles":4,"ga_population":14,"ga_generations":3,"pso_particles":8,"pso_iterations":4}'
```

Duas restrições vêm da estrutura de laço, não de preferência:
`ga_generations >= 2` (com 1 geração não há crossover nem mutação) e
`pso_iterations >= 2` (com 1 iteração não há atualização de velocidade).
Abaixo disso a fase vira amostragem aleatória. A aritmética está em
[`COMO_FUNCIONA.md`](COMO_FUNCIONA.md#orçamento-das-fases).

---

## 8. Testes

```bash
pytest -q -m "not slow"     # 44 rápidos, ~1 min
pytest -q                   # 50, incluindo os que treinam modelos de verdade
```

Os 6 testes `slow` treinam modelos e levam alguns minutos. Um deles injeta
ruído numa base e confirma que a seleção de variáveis descarta as colunas
injetadas — é o teste que falha se a busca parar de fazer o que promete.
