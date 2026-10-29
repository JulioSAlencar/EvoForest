# Resultados — o que foi executado e o que os números dizem

> Gerado a partir dos **180 JSON** de `paper/results/` com
> `evoforest analyze --results-dir paper/results --out-dir paper/analysis`
> e `paper/scripts/posthoc_controle.py`.
> A análise **não treina modelo nenhum**: ela lê os JSON. As tabelas abaixo
> podem ser reproduzidas a qualquer momento sem repetir o experimento.
>
> Atualizado em 21/09/2026, quando `credit-card-fraud` terminou e o
> experimento ficou **completo nas dez bases**. A versão anterior deste
> documento descrevia o recorte de nove bases (N = 9); onde os dois divergirem,
> vale este.

---

## 1. O que rodou

| | |
|---|---|
| Bases | **10** de 10 de `config/datasets.yaml` |
| Métodos | 6 (os da tabela de ablação) |
| Sementes | 3 (0, 1, 2) |
| Orçamento | 300 avaliações, **igual para todos** |
| Modo | `cash` — o otimizador também escolhe o algoritmo |
| Execuções | **180** JSON em `paper/results/` |
| CPU | **16,1 h** (`EVOFOREST_N_JOBS=1`) |
| Erros | 0 |

Custo por base (soma das 18 execuções de cada uma):

| Base | h | | Base | h |
|---|---:|---|---|---:|
| credit-card-fraud | 6,74 | | kc1 | 0,94 |
| spambase | 2,49 | | qsar-biodeg | 0,93 |
| phoneme | 1,55 | | breast_cancer | 0,59 |
| adult | 1,42 | | credit-g | 0,57 |
| | | | climate-model-crashes | 0,49 |
| | | | blood-transfusion | 0,42 |

`credit-card-fraud` sozinha custou **42% do experimento inteiro** — mais que as
outras nove somadas (9,4 h). Era a base que faltava na rodada de 13/09 e a
razão pela qual ela faltava.

---

## 2. O resultado principal, em uma frase

**A busca faz o que promete; o ganho não sobrevive ao holdout.**

O `ga_pso` encontra as melhores soluções segundo o critério que ele otimiza —
é o primeiro colocado em fitness de validação cruzada, com folga, em **7 das 10
bases**. Quando essas mesmas soluções são medidas no conjunto de teste, ele cai
para o terceiro lugar, atrás de `grid_search` e `random_search`.

| Métrica | O que é | Rank do `ga_pso` (1 = melhor) |
|---|---|---|
| `best_fitness` | fitness em CV sobre o treino — **o que a busca otimiza** | **1,50** (1º de 6) |
| `balanced_accuracy` | acurácia balanceada no holdout — **o que importa** | 3,40 (3º de 6) |

Esse descolamento não é ruído nem bug: é o viés de seleção descrito por Cawley
e Talbot (2010), e a §3.3 mostra o mecanismo. É o achado mais interessante do
trabalho e deve ser o eixo da discussão, não uma nota de rodapé.

**O que a décima base mudou.** A conclusão substantiva é a mesma do recorte de
nove bases. O que mudou foi a **resolução estatística**: com N = 10 o Wilcoxon
pareado exato passa a ter piso 2/2¹⁰ = 0,00195, abaixo do limiar de Holm do
primeiro passo (0,05/15 = 0,0033). Em nove bases nenhum par podia ser
significativo *por construção*; agora **oito pares são** em `best_fitness`,
incluindo `ga_pso` vs `random_search_joint` — exatamente o par que responde à
pergunta de pesquisa (§4).

---

## 3. As tabelas

### 3.1 Fitness em validação cruzada — o que a busca otimiza

Média das 3 sementes. **Negrito** = melhor da linha.

| Base | default | grid | random | seq. FS→HPO | random joint | **ga_pso** |
|---|---:|---:|---:|---:|---:|---:|
| adult | 0,7516 | 0,7628 | 0,7627 | 0,7627 | 0,7566 | **0,7663** |
| blood-transfusion | 0,6201 | 0,6367 | **0,6505** | **0,6505** | 0,6447 | 0,6496 |
| breast_cancer | 0,9305 | 0,9598 | 0,9598 | 0,9486 | 0,9673 | **0,9746** |
| climate-model-crashes | 0,5870 | 0,7371 | 0,7442 | 0,7691 | 0,7514 | **0,7908** |
| **credit-card-fraud** | 0,8034 | 0,8709 | 0,8788 | 0,8893 | 0,8792 | **0,8912** |
| credit-g | 0,6314 | 0,6753 | 0,6810 | 0,6781 | 0,6709 | **0,6931** |
| kc1 | 0,5751 | 0,6410 | 0,6434 | **0,6532** | 0,6448 | 0,6521 |
| phoneme | 0,8320 | 0,8636 | 0,8642 | 0,8640 | 0,8556 | **0,8677** |
| qsar-biodeg | 0,8187 | 0,8451 | 0,8454 | 0,8473 | 0,8533 | **0,8552** |
| spambase | 0,9181 | 0,9446 | **0,9452** | 0,9421 | 0,9402 | 0,9437 |
| **vitórias** | 0 | 0 | 1,5 | 1,5 | 0 | **7** |

Friedman: χ² = 33,05, **p = 0,0000037** (N = 10 bases, k = 6 métodos).
Ranks médios: `ga_pso` 1,50 · `sequential_fs_hpo` 2,80 · `random_search` 2,90 ·
`random_search_joint` 3,70 · `grid_search` 4,10 · `default` 6,00.

**Leitura:** sob orçamento idêntico, o esquema alternado é o que melhor explora
o espaço conjunto. A alternância GA/PSO não é decorativa — ela produz soluções
com fitness mais alto que a amostragem aleatória conjunta (`random_search_joint`,
rank 3,70), que é o controle certo para essa afirmação, e agora com
significância (p = 0,00195, Wilcoxon-Holm; §4). E consegue isso gastando
**menos** orçamento: 260 avaliações em média contra as 300 dos baselines,
porque cache hits não consomem orçamento (§5).

### 3.2 Acurácia balanceada no holdout — o que importa

| Base | d | default | grid | random | seq. FS→HPO | random joint | ga_pso |
|---|---:|---:|---:|---:|---:|---:|---:|
| adult | 14 | 0,7498 | 0,7651 | **0,7697** | **0,7697** | 0,7560 | 0,7607 |
| blood-transfusion | 4 | 0,6201 | 0,6228 | 0,6184 | 0,6184 | 0,6072 | **0,6323** |
| breast_cancer | 30 | 0,9514 | **0,9583** | **0,9583** | 0,9451 | 0,9481 | 0,9521 |
| climate-model-crashes | 18 | 0,7205 | 0,8030 | 0,7929 | 0,7189 | **0,8266** | 0,7761 |
| **credit-card-fraud** | 30 | **0,9166** | 0,8832 | 0,8995 | 0,8832 | 0,8499 | 0,8833 |
| credit-g | 20 | 0,6476 | **0,6901** | 0,6810 | 0,6282 | 0,6587 | 0,6615 |
| kc1 | 21 | 0,5883 | 0,6694 | 0,6515 | 0,6368 | **0,6713** | 0,6575 |
| phoneme | 5 | 0,8563 | **0,8914** | 0,8893 | 0,8882 | 0,8844 | 0,8891 |
| qsar-biodeg | 41 | 0,8057 | 0,8351 | **0,8398** | 0,8328 | 0,8375 | 0,8281 |
| spambase | 57 | 0,9328 | 0,9498 | **0,9533** | 0,9459 | 0,9462 | 0,9435 |
| **vitórias** | | 1,0 | 2,5 | 3,0 | 0,5 | 2,0 | 1,0 |

Vitórias fracionárias são empates exatos divididos: `grid_search` e
`random_search` empatam em `breast_cancer`; `random_search` e
`sequential_fs_hpo` empatam em `adult`.

Friedman: χ² = 18,40, **p = 0,00248** (N = 10, k = 6).
Ranks médios: `grid_search` 2,15 · `random_search` 2,25 · `ga_pso` 3,40 ·
`random_search_joint` 3,80 · `sequential_fs_hpo` 4,60 · `default` 4,80.

**Leitura:** todo método de busca supera o `default` na média dos ranks — mas
note que a única vitória do `default` em holdout é justamente em
`credit-card-fraud`, e a §3.6 explica por que essa linha específica não deve
ser lida como as outras. Entre os métodos de busca, a ordem se inverte em
relação à tabela anterior, e os que **não** mexem na máscara de variáveis ficam
na frente.

> **Detalhe a registrar:** em `adult` e `blood-transfusion`, o
> `sequential_fs_hpo` produz valores **idênticos** aos do `random_search`. Não
> é erro de cópia: nessas bases a fase 1 do baseline sequencial escolhe o corte
> de 100% das variáveis, e a fase 2 é exatamente um Random Search sobre
> hiperparâmetros com a máscara cheia — os dois métodos viram o mesmo
> algoritmo. É o comportamento correto do baseline, e vale mencionar no texto
> como evidência de que o filtro por informação mútua não força corte onde não
> há ganho.

### 3.3 O mecanismo: quem otimiza mais, transfere menos

Diferença média entre o que o método **estimou** em CV e o que ele **entregou**
no holdout, por método (10 bases):

| Método | seleciona variáveis? | busca adaptativa? | fitness CV − BA holdout |
|---|:---:|:---:|---:|
| `default` | não | não | −0,0321 |
| `grid_search` | não | não | −0,0131 |
| `random_search` | não | não | −0,0079 |
| `random_search_joint` | **sim** | não | −0,0022 |
| **`ga_pso`** | **sim** | **sim** | **+0,0100** |
| `sequential_fs_hpo` | **sim** | parcial | **+0,0138** |

Os três métodos que usam todas as variáveis **subestimam** o próprio
desempenho (gap negativo). Os dois que selecionam variáveis *e* otimizam de
forma dirigida — `ga_pso` e `sequential_fs_hpo` — **superestimam**. A ordem dos
seis métodos é idêntica à do recorte de nove bases: a décima base não perturbou
o padrão, o que é evidência a favor dele.

Esse é o argumento a defender na banca: o estimador interno (CV estratificada
sobre o treino, 5 folds ou 3 em bases grandes) é ruidoso, e **quanto mais
eficaz é a busca, mais ela explora o ruído desse estimador em vez do sinal**. O
`random_search_joint` também seleciona variáveis, mas por amostragem aleatória:
não consegue perseguir o ruído, e por isso não paga o preço. O `ga_pso`
consegue — e paga.

Não é defeito da implementação: é a consequência conhecida de otimizar uma
estimativa em vez da quantidade de interesse. Os caminhos de tratamento
(nested CV, validação interna repetida, penalização mais forte, seleção por
estabilidade entre folds) são o material natural da seção de trabalhos
futuros.

### 3.4 O par que carrega a tese: `ga_pso` vs `random_search_joint`

Mesmo espaço, mesmo orçamento, mesma capacidade de mexer em variáveis,
algoritmo e hiperparâmetros. A única diferença é ser adaptativo.

| Base | ga_pso | random joint | Δ |
|---|---:|---:|---:|
| credit-card-fraud | 0,8833 | 0,8499 | **+0,0333** |
| blood-transfusion | 0,6323 | 0,6072 | **+0,0251** |
| adult | 0,7607 | 0,7560 | +0,0047 |
| phoneme | 0,8891 | 0,8844 | +0,0047 |
| breast_cancer | 0,9521 | 0,9481 | +0,0040 |
| credit-g | 0,6615 | 0,6587 | +0,0028 |
| spambase | 0,9435 | 0,9462 | −0,0027 |
| qsar-biodeg | 0,8281 | 0,8375 | −0,0093 |
| kc1 | 0,6575 | 0,6713 | −0,0137 |
| climate-model-crashes | 0,7761 | 0,8266 | **−0,0505** |

**6 vitórias a 4 em holdout, com magnitudes pequenas: empate.** Em fitness de
CV o mesmo par é **10 a 0** para o `ga_pso`, agora com p = 0,00195 sob
Wilcoxon-Holm — significativo. A resposta à pergunta de pesquisa, com os dados
que existem, é: **o ganho de ser adaptativo é real e mensurável na busca, e não
sobrevive à generalização**.

Isso é um resultado, não um fracasso. Um TCC que mede honestamente e conclui
"o ganho não se confirmou no holdout, e eis o mecanismo" vale mais que um que
força uma conclusão positiva.

### 3.5 Economia de variáveis

Média de variáveis selecionadas (`default`, `grid_search` e `random_search` usam
sempre todas — não selecionam):

| Base | d | seq. FS→HPO | random joint | ga_pso |
|---|---:|---:|---:|---:|
| adult | 14 | 14,0 | 8,3 | 8,3 |
| breast_cancer | 30 | 15,0 | 15,3 | 13,3 |
| climate-model-crashes | 18 | 9,0 | 10,0 | 9,0 |
| **credit-card-fraud** | 30 | 10,3 | 17,0 | 16,7 |
| credit-g | 20 | 8,3 | 13,0 | 10,3 |
| kc1 | 21 | 12,3 | 8,3 | 12,3 |
| qsar-biodeg | 41 | 30,7 | 18,0 | 20,0 |
| spambase | 57 | 28,3 | 34,3 | 38,3 |
| phoneme | 5 | 5,0 | 5,0 | 5,0 |
| blood-transfusion | 4 | 4,0 | 4,0 | 3,7 |

O `ga_pso` entrega modelos com **cerca de metade das variáveis** nas bases de
dimensionalidade média e desempenho de holdout equivalente ao dos métodos que
usam todas. Em `credit-card-fraud` ele corta 30 → 16,7 mantendo AUC de 0,951.
Em `phoneme` (d = 5) ele mantém as 5 — comportamento correto: essa base é o
**caso de controle** declarado em `config/datasets.yaml`, onde a seleção não
deveria ajudar, e de fato não ajuda. Que o método não invente corte onde não há
redundância é evidência a favor dele.

Interpretabilidade e custo de coleta com desempenho preservado é um resultado
defensável por si só, e independe da discussão do §3.3.

### 3.6 `credit-card-fraud`: leia esta linha com a ressalva

A base entrou no protocolo com `max_samples: 30000` e subamostragem
estratificada **proporcional**. A proporção é preservada, e é exatamente esse o
problema: das 492 fraudes originais sobram **52**, e o holdout de 20% fica com
**cerca de 10 exemplos da classe minoritária**.

Consequência aritmética: a revocação da classe positiva só assume valores
múltiplos de 1/10, então a acurácia balanceada da base só pode variar em
degraus de ≈ 0,05. Os valores observados mostram isso sem disfarce — o
`default`, por exemplo, deu 0,7999 / 0,9499 / 0,9998 nas três sementes.

| Método | BA (média) | ROC AUC (média) |
|---|---:|---:|
| `default` | 0,9166 | 0,9452 |
| `grid_search` | 0,8832 | **0,9597** |
| `random_search` | 0,8995 | 0,9104 |
| `sequential_fs_hpo` | 0,8832 | 0,9292 |
| `random_search_joint` | 0,8499 | 0,9563 |
| `ga_pso` | 0,8833 | 0,9512 |

A vitória do `default` em BA nessa base é **uma semente sortuda com 10
positivos**, não evidência de que não buscar seja melhor sob desbalanceamento
severo: pela AUC, que usa o ranqueamento inteiro e não um limiar, o `default` é
o penúltimo. No texto do TCC:

- reporte a base **com a subamostragem declarada** (30.000 de 284.807; 52 das
  492 fraudes) — a §1 de `config/datasets.yaml` já exige isso;
- para essa base, prefira **AUC** na leitura, e diga por quê;
- registre como limitação, com a correção óbvia para um trabalho futuro:
  subamostrar preservando **todas** as 492 fraudes, ou elevar `max_samples`
  (o custo já medido: 6,7 h com 30.000; a base inteira seria ordens de
  grandeza mais cara).

---

## 4. O que os testes estatísticos conseguem (e não conseguem) afirmar

O Friedman rejeita a hipótese nula nas três métricas — os métodos **não** são
equivalentes.

| | balanced_accuracy | best_fitness | eff95 |
|---|---|---|---|
| Friedman | χ²=18,40, p=0,00248 | χ²=33,05, p=0,0000037 | χ²=25,72, p=0,00010 |
| Nemenyi (CD = 2,3845), pares significativos | 3 | 4 | 3 |
| Wilcoxon-Holm (15 pares), significativos | 0 | **8** | 0 |

**A mudança que N = 10 trouxe.** Com 15 pares, Holm exige p ≤ 0,05/15 = 0,0033
no primeiro passo. O menor p atingível pelo Wilcoxon exato é 2/2^N: com N = 9
era 0,0039 — acima do limiar, e **nenhum par podia ser significativo, por
construção**. Com N = 10 o piso cai para 0,00195 e o teste passa a ter
resolução. Os oito pares separados em `best_fitness`:

| par | p |
|---|---:|
| `default` vs `grid_search` / `random_search` / `sequential_fs_hpo` / `random_search_joint` / `ga_pso` | 0,00195 |
| **`random_search_joint` vs `ga_pso`** | **0,00195** |
| `grid_search` vs `ga_pso` | 0,00391 |
| `grid_search` vs `random_search` | 0,00586 |

Em `balanced_accuracy` e `eff95` continuam zero: lá o sinal não é unânime entre
as bases, e nenhum par chega ao piso.

Pares separados pelo Nemenyi (quase sempre envolvendo o `default`):

- **balanced_accuracy**: `default` vs `grid_search`, `default` vs `random_search`,
  `grid_search` vs `sequential_fs_hpo`
- **best_fitness**: `default` vs `ga_pso`, `default` vs `sequential_fs_hpo`,
  `default` vs `random_search`, `grid_search` vs `ga_pso`
- **eff95**: `default` vs `grid_search`, `default` vs `ga_pso`,
  `default` vs `sequential_fs_hpo`

Com N = 10 e k = 6 a diferença crítica do Nemenyi é **CD = 2,38 posições de
rank** (era 2,51 com N = 9) — ainda larga, ainda só enxerga abismos. Vale
registrar no texto: é uma limitação do desenho, não do resultado.

### 4.1 Pós-hoc controle-contra-o-resto

`paper/scripts/posthoc_controle.py` compara **só** o `ga_pso` contra os cinco
baselines (família de 5, não de 15), que é a família que o desenho do trabalho
justifica. Saídas em `paper/analysis/posthoc_controle_*.txt`:

- **`best_fitness`**: o `ga_pso` separa-se dos **cinco** baselines
  (p entre 0,00195 e 0,00977, todos passando em Holm), com 10-0 contra
  `default` e `random_search_joint`. É o resultado mais forte do trabalho.
- **`balanced_accuracy`**: **nenhuma** separação (menor p = 0,049). O `ga_pso`
  fica em 6-4 contra `random_search_joint` e 2-8 contra `grid_search`.
- **`eff95`**: três comparações estão **no piso do teste e ainda assim não
  passam em Holm** — o script marca com `!` e avisa. Aqui "não significativo"
  não afirma equivalência; afirma que o teste ficou sem resolução por empates.

Conclusões que o experimento sustenta, e só essas:

1. ✅ Buscar supera não buscar (`default` perde para todos, com significância).
2. ✅ O `ga_pso` lidera em fitness de CV, com folga, consistência (7/10 bases)
   e **significância contra os cinco baselines**.
3. ✅ O efeito de ser **adaptativo** existe e é mensurável na busca:
   `ga_pso` > `random_search_joint` em CV, 10-0, p = 0,00195.
4. ✅ Existe um descolamento sistemático entre CV e holdout nos métodos que
   selecionam variáveis de forma dirigida.
5. ❌ **Não** se sustenta que o `ga_pso` supere os baselines em holdout.
6. ❌ **Não** se sustenta que qualquer par de métodos de busca difira entre si
   em holdout.

### Sobre a métrica `eff95`

`eff95` conta avaliações até o método atingir 95% do melhor fitness que **ele
próprio** alcançou. Com acurácia balanceada entre 0,58 e 0,97, 95% do melhor é
um limiar baixo: a primeira configuração razoável já o cruza. O resultado é que
o `default` "vence" com 1,0 — ele faz **uma** avaliação — e sete das dez bases
dão 1,0 para quase todos os métodos.

**A métrica é pouco informativa como está** e não deve embasar conclusão
alguma no TCC. Se for mantida no texto, mantenha com essa ressalva. Uma versão
útil exigiria limiar relativo ao intervalo observado (por exemplo, 95% do
caminho entre o fitness do `default` e o melhor da base), o que é computável
sobre os JSON existentes **sem reexecutar nada**.

---

## 5. Contabilidade do orçamento

Média por execução, nas 180:

| Método | avaliações usadas | cache hits | observação |
|---|---:|---:|---|
| `default` | 1 | 0 | uma configuração, por definição — ver nota abaixo |
| `grid_search` | 264 | 0 | grade por modelo, orçamento dividido por 3; sobra o resto |
| `random_search` | 300 | 0 | consome tudo |
| `sequential_fs_hpo` | 300 | 0 | consome tudo |
| `random_search_joint` | 300 | 0 | consome tudo |
| **`ga_pso`** | **260** | **37** | 4/4 ciclos completos nas **30** execuções |

Dois pontos para o texto:

- **O `ga_pso` treinou menos modelos que os baselines** (260 contra 300), porque
  cache hits — elite do GA reavaliado, warm start entre fases — não consomem
  orçamento. A comparação é, portanto, **conservadora contra o método
  proposto**. Reporte `budget.used`, não o orçamento nominal.
- **A parametrização calibrada funcionou como projetado**: custo nominal 297 ≤
  300, e as 30 execuções de `ga_pso` completaram os 4 ciclos. Nenhuma foi
  truncada por `BudgetExhausted`, e nenhum `<<< CONFIG DIVERGENTE` apareceu no
  lote.

> ⚠️ **Sobre o nome `default`.** Esse baseline avalia o **ponto central do
> espaço de busca** (Random Forest com `n_estimators=175`, `max_depth=16`,
> `min_samples_leaf=10`…), **não** os valores padrão do scikit-learn. Ele
> continua sendo o piso correto — uma configuração fixa e não buscada —, mas
> não pode ser descrito no TCC como "hiperparâmetros padrão da biblioteca".

---

## 6. Arquivos gerados

Em `paper/analysis/` (reproduzível a qualquer momento; não versionado):

| Arquivo | Conteúdo |
|---|---|
| `execucoes_brutas.csv` | uma linha por execução — **180** linhas |
| `ablacao.csv` | média ± desvio das sementes, por base e método |
| `matriz_balanced_accuracy.csv` | base × método (holdout) |
| `matriz_best_fitness.csv` | base × método (CV) |
| `matriz_eff95.csv` | base × método (eficiência) |
| `estatistica.json` | Friedman, Nemenyi e Wilcoxon-Holm das três métricas |
| `posthoc_controle_<métrica>.txt` | `ga_pso` contra os cinco baselines (família de 5) |
| `convergencia_<base>.png` | **10** curvas, x = avaliações acumuladas |
| `cd_balanced_accuracy.png` | diagrama de Critical Difference |

No diagrama de CD, a barra de CD é **mais larga que o intervalo de ranks**.
Não é erro de desenho: significa que quase nenhum par difere
significativamente em holdout — a mesma leitura do §4.

### Como refazer tudo do zero

```bash
# 1. as 180 execuções (~16 h de CPU; pula o que já tem JSON)
EVOFOREST_N_JOBS=1 evoforest benchmark --model cash --seeds 0,1,2 \
    --budget 300 --results-dir paper/results

# 2. tabelas, testes e figuras (segundos; não treina nada)
evoforest analyze --results-dir paper/results --out-dir paper/analysis

# 3. pós-hoc controle-contra-o-resto, uma vez por métrica
python paper/scripts/posthoc_controle.py --matriz paper/analysis/matriz_best_fitness.csv
python paper/scripts/posthoc_controle.py --matriz paper/analysis/matriz_balanced_accuracy.csv
python paper/scripts/posthoc_controle.py --matriz paper/analysis/matriz_eff95.csv --menor-e-melhor
```

---

## 7. Roteiro sugerido para a Seção 9 do TCC

1. Tabela das **dez** bases, com a subamostragem de `adult` e
   `credit-card-fraud` declarada (§3.6).
2. Tabela de fitness em CV + Friedman → **o método proposto lidera a busca**,
   agora com pós-hoc significativo contra os cinco baselines.
3. Tabela de holdout + Friedman → **a liderança não se transfere**.
4. Tabela do §3.3 (gap CV → holdout) → **o mecanismo**, com Cawley e Talbot.
5. Par `ga_pso` vs `random_search_joint` (§3.4) → **resposta à pergunta de
   pesquisa**: o efeito adaptativo existe na busca (10-0, p = 0,00195) e não
   sobrevive à generalização (6-4, sem significância).
6. Economia de variáveis (§3.5) → **resultado positivo independente**.
7. Limitações: N = 10 e o poder do pós-hoc (§4); `eff95` pouco informativa;
   uma única partição de holdout por base; a resolução de ≈ 0,05 em
   `credit-card-fraud` (§3.6).
8. Trabalhos futuros: nested CV ou validação repetida para fechar o gap;
   subamostragem que preserve todas as fraudes; mais bases para dar poder ao
   pós-hoc.
