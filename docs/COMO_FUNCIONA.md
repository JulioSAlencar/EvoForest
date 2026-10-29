# Como funciona

O método, e por que cada peça é do jeito que é. Para rodar, veja
[`USO.md`](USO.md); para a referência arquivo por arquivo,
[`REFERENCIA.md`](REFERENCIA.md).

---

## O problema

Três decisões costumam ser tomadas em sequência, cada uma congelando a
anterior: escolher o algoritmo, escolher as variáveis, ajustar os
hiperparâmetros. O problema disso é que as três interagem. O subconjunto de
variáveis que é bom para uma Random Forest rasa não é o mesmo que é bom para um
gradient boosting profundo; escolher variáveis com o modelo em configuração
padrão e depois ajustar o modelo sobre essas variáveis é otimizar num ponto que
já não é o ponto relevante.

O EvoForest trata as três como um problema só, sob orçamento fixo de
avaliações — instância do problema **CASH** (*Combined Algorithm Selection and
Hyperparameter optimization*) restrita a modelos baseados em árvores, estendida
com seleção de variáveis.

## Função de aptidão

```
fitness(s, h) = BA_cv(s, h) − α · (|s| / d)
```

`s` = máscara binária de variáveis, `h` = gene de modelo + hiperparâmetros,
`BA_cv` = acurácia balanceada média em validação cruzada estratificada sobre o
treino (5 folds, ou 3 se a base tiver mais de 5.000 amostras), `|s|` =
variáveis ativas, `d` = total, `α = 0.01`.

O termo de penalização é um critério de **desempate**: entre duas soluções de
desempenho equivalente, vence a mais enxuta, mas o otimizador nunca sacrifica
desempenho relevante para cortar variáveis. Com α = 0.01, eliminar todas as
variáveis valeria 0,01 de acurácia balanceada — menos do que o ruído entre
folds.

Acurácia balanceada, e não acurácia: bases desbalanceadas premiariam o
classificador que sempre responde a classe majoritária.

## Protocolo experimental

```
base --[80/20 estratificado, semente fixa]--> treino | holdout
                                                |         |
                              CV 5 folds p/ fitness       |
                                                          |
                                    métricas reportadas ──┘
```

O holdout é tocado uma única vez, ao final, por `evaluate_holdout`. **Nenhum
otimizador tem acesso a ele**, e a mesma regra vale para os baselines — senão a
comparação seria injusta. Otimizar contra o conjunto de teste produz números
bonitos que não se sustentam em dado novo; é o viés de seleção documentado por
Cawley e Talbot (2010).

O pré-processamento (imputação, normalização, codificação de categóricas) faz
parte do `Pipeline` e é ajustado **dentro** de cada fold. Ajustá-lo fora
vazaria estatísticas dos folds de validação para o treino — uma forma sutil de
leakage que infla o resultado sem que nada pareça errado.

## Espaço de busca hierárquico (CASH)

Uma solução é `(máscara binária de variáveis, vetor h)`, com

```
h = [ gene_modelo | p_1 p_2 ... p_K ]      K = max(k_i) = 7, dim(h) = 8
```

O gene de modelo seleciona RF, XGBoost ou LightGBM; cada modelo consome as
primeiras `k_i` dimensões de parâmetro e as demais ficam inativas. É a
codificação padrão para espaços condicionais em CASH.

Os hiperparâmetros são normalizados para `[0,1]`, então o PSO não precisa saber
que `max_depth` é inteiro e `learning_rate` é log-uniforme; a tradução fica em
`decode`. Uma partícula sempre se move num hipercubo unitário, e a semântica
mora num lugar só.

`--model cash` ativa a seleção de algoritmo. `--model random_forest` (ou
`xgboost`, `lightgbm`) fixa o modelo, para comparações controladas modelo a
modelo.

## Ciclo alternado: quem otimiza o quê

```
GA  → genes DISCRETOS : máscara de variáveis + gene de modelo
PSO → genes CONTÍNUOS : hiperparâmetros do modelo escolhido

s, g ← todas as variáveis, primeiro modelo
repita n_cycles vezes:
    fase GA : hiperparâmetros congelados, evolui s e g
    fase PSO: s e g congelados, evolui as dimensões ativas de h
```

### Por que o gene de modelo fica no GA

A semântica das dimensões de hiperparâmetro é **condicional ao modelo**: a
dimensão 2 é `min_samples_split` na Random Forest e `learning_rate` no XGBoost.
Uma partícula do PSO que atravessasse a fronteira entre modelos carregaria
velocidade acumulada apontando para um espaço de outra semântica — o vetor de
movimento deixaria de significar qualquer coisa. No GA, trocar de modelo é uma
mutação pontual, sem estado acumulado a corromper.

### Warm start e elitismo global são obrigatórios

Cada fase parte do melhor ponto que a outra encontrou, e o melhor par já visto
é preservado globalmente. Sem isso o PSO desfaz o trabalho do GA a cada ciclo, e
a alternância vira ruído: o método devolveria a última solução produzida em vez
da melhor, e seria penalizado por terminar num ponto ruim que ele mesmo já
havia superado.

### `_run_ga` — genes discretos

Máscara e gene de modelo, hiperparâmetros congelados: seleção por torneio (e
não roleta — a aptidão pode ser negativa), crossover uniforme na máscara, gene
de modelo herdado de um dos pais por sorteio, mutação bit-flip, mutação
**discreta** do gene de modelo (salta sempre para um modelo *diferente*, no
centro da faixa dele), elite intacto entre gerações, e reparo de máscara vazia
antes de qualquer avaliação.

### `_run_pso` — genes contínuos

Hiperparâmetros, com máscara e modelo congelados: partícula 0 = warm start,
`v = w·v + c₁r₁(pbest−x) + c₂r₂(gbest−x)`, **clip obrigatório** em `[0,1]`, e
movimenta **apenas** `space.active_dims(h)` — as demais posições são copiadas da
semente e nunca escritas, de modo que a fase não pode trocar de modelo nem
perturbar dimensões inativas.

## Orçamento

O orçamento é a **moeda comum** que torna a comparação justa. Grid Search não
tem gerações, o GA tem, o PSO tem iterações: nenhuma dessas unidades é
comparável. O que é comparável é quantas vezes cada método efetivamente
**treinou um modelo**.

Duas situações não consomem orçamento, porque não há treinamento novo:

- **cache hit**: a configuração já foi avaliada antes — metaheurísticas
  reavaliam a mesma solução o tempo todo por causa do elitismo;
- **máscara vazia**: solução inválida, rejeitada antes de chegar ao estimador.

Cache hits são contabilizados e reportados separadamente: a taxa de
aproveitamento é um dado do experimento, não um detalhe de implementação. Em
bases de baixa dimensionalidade ela é alta (com d = 4 o espaço de máscaras tem
16 pontos), e o GA+PSO chega a treinar **menos** modelos que os baselines — o
que é conservador contra o método proposto.

### Orçamento das fases

```
nominal = 1 + n_cycles · (ga_population·ga_generations + pso_particles·pso_iterations)
```

Como cache hits não consomem orçamento, `nominal ≤ budget` garante que a
execução termine naturalmente, com todos os ciclos completos.

Os **defaults da classe** (`n_cycles=5`, GA 20×3, PSO 15×3) custam **526** e não
cabem em 300. É por isso que `evoforest run` deriva a configuração do orçamento
em vez de usar os defaults: sob 300 avaliações a busca seria interrompida no
meio do terceiro ciclo, e o método executado não seria o método descrito.

Para `--budget 300` a derivação devolve:

| | valor |
|---|---:|
| `n_cycles` | 4 |
| `ga_population` × `ga_generations` | 14 × 3 |
| `pso_particles` × `pso_iterations` | 8 × 4 |
| nominal | 297 ≤ 300 |

Quatro ciclos é o **máximo** que ainda comporta fases não degeneradas dentro de
300 avaliações: exigindo população ≥ 12 em ≥ 3 gerações e enxame ≥ 8 em ≥ 3
iterações, o custo mínimo por ciclo é 60, e `1 + 5·60 = 301 > 300`.

Duas restrições estruturais vêm da estrutura de laço, não de preferência:
**`ga_generations ≥ 2`** (com 1 geração não há crossover nem mutação) e
**`pso_iterations ≥ 2`** (com 1 iteração não há atualização de velocidade).
Abaixo disso a fase vira amostragem aleatória.

A aritmética completa, incluindo o piso de cache hits garantidos, está em
`src/evoforest/tuning.py` e é inspecionável com `evoforest calibrate`.

## Os baselines, e o que cada um elimina

| Método | Conjunto? | Adaptativo? | O que ele elimina como explicação |
|---|:---:|:---:|---|
| `default` | não | não | "o ganho é da base, não da busca" |
| `grid_search` | não | não | "a grade manual daria o mesmo" |
| `random_search` | não | não | "qualquer busca com 300 avaliações chegaria lá" |
| `sequential_fs_hpo` | não | parcial | "bastaria selecionar antes e ajustar depois" |
| `random_search --joint` | **sim** | não | "o ganho é de otimizar junto, não de adaptar" |
| `ga_pso` | **sim** | **sim** | — o método proposto |

O par que carrega a tese é `ga_pso` **vs** `random_search --joint`: os dois
otimizam variáveis, algoritmo e hiperparâmetros ao mesmo tempo, com o mesmo
orçamento; a única diferença é que um é adaptativo e o outro não.

Um número isolado não diz nada. Uma acurácia balanceada de 0,89 pode ser 0,89
porque o método funciona ou porque a base é fácil — em `phoneme`, o `default`
sozinho já chega a 0,856. É a **diferença entre métodos** que responde alguma
coisa, e é por isso que os baselines existem.

## Análise estatística

- **Friedman** com bloco = **base**. As sementes são agregadas pela média
  *dentro de cada base* antes do teste: N = número de bases, não de execuções.
- **Nemenyi** com `CD = q_α·√(k(k+1)/6N)`.
- **Wilcoxon pareado com correção de Holm**, complementar e não substituto —
  ranks médios produzem conclusões dependentes do conjunto de métodos incluído
  (Benavoli, Corani & Mangili, 2016).
- **Eficiência**: avaliações até 95% do melhor fitness do próprio método (rank
  invertido).

Com poucas bases o poder é baixo por construção: com N = 10 e k = 6 a
diferença crítica do Nemenyi já é 2,38 posições de rank, larga o bastante para
não separar quase nada. Isso não é defeito da implementação; é o que o teste
tem a dizer com esse N.

O Wilcoxon-Holm é sensível ao N de um jeito abrupto, e vale saber antes de
desenhar o experimento: o menor p que o teste exato pode devolver é 2/2^N. Com
N = 9 isso dá 0,0039, acima do limiar de Holm para 15 pares (0,05/15 = 0,0033),
e **nenhum par pode ser significativo, quaisquer que sejam os dados**. Com
N = 10 o piso cai para 0,00195 e o teste passa a ter resolução. Uma base a mais
mudou a conclusão do pós-hoc mais que qualquer ajuste de método.

## Referências

- Cawley, G. C.; Talbot, N. L. C. (2010). *On over-fitting in model selection
  and subsequent selection bias in performance evaluation*. JMLR 11.
- Demšar, J. (2006). *Statistical comparisons of classifiers over multiple data
  sets*. JMLR 7.
- Benavoli, A.; Corani, G.; Mangili, F. (2016). *Should we really use post-hoc
  tests based on mean-ranks?* JMLR 17.
- Thornton, C. et al. (2013). *Auto-WEKA: combined selection and hyperparameter
  optimization of classification algorithms*. KDD.
