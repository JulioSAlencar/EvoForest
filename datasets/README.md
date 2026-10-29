# Bases baixadas manualmente

Este diretório guarda arquivos de dados obtidos fora do `fetch_openml`. Os
arquivos brutos **não são versionados** (ver `.gitignore`): o que torna a base
reproduzível é o par **ID do OpenML + md5**, registrado em
`config/datasets.yaml` e conferido abaixo.

O pipeline procura, por convenção:

```
datasets/<nome-da-base>/<qualquer-coisa>-<openml_id>.arff
```

Se o arquivo existir, ele tem **precedência** sobre o download e nenhuma
requisição de rede é feita. Se não existir, o comportamento é o de sempre
(`fetch_openml`). O diretório pode ser mudado com `EVOFOREST_DATASETS_DIR`.

O ID continua sendo registrado no `Dataset` e no JSON de resultado, então a
proveniência não muda: é o mesmo conteúdo do OpenML, obtido por outro meio.

## credit-card-fraud

| | |
|---|---|
| Arquivo | `datasets/credit-card-fraud/creditcard-1597.arff` |
| Tamanho | 150.829.308 bytes (150,8 MB) |
| OpenML ID | **1597** (nome no OpenML: `creditcard`) |
| md5 | `178bcf9bb1f31a3dfe12d0e577884add` |
| Instâncias | 284.807 |
| Preditores | 30 (`Time`, `V1`–`V28`, `Amount`) |
| Alvo | `Class` (`default_target_attribute` declarado pelo OpenML) |
| Fraudes | 492 (razão de desbalanceamento 577,9:1) |

**Por que local.** O download de 150,8 MB pelo `fetch_openml` trunca de forma
reprodutível em ~25 MB nesta rede — verificado em nove tentativas com conferência
de md5, tanto para o id 1597 quanto para a alternativa 42397. As outras nove
bases, todas abaixo de 10 MB, baixam sem problema. É limitação de rede, não do
projeto.

**O arquivo é byte a byte idêntico ao do OpenML**: o md5 acima é exatamente o
`md5_checksum` que o OpenML declara para o dataset 1597. Nada foi convertido,
reamostrado ou reformatado.

### Como obter

```bash
mkdir -p datasets/credit-card-fraud
curl -L -o datasets/credit-card-fraud/creditcard-1597.arff \
    https://openml.org/data/v1/download/1673544/creditcard.arff

# conferência obrigatória — o download truncado é silencioso
md5sum datasets/credit-card-fraud/creditcard-1597.arff
# deve imprimir: 178bcf9bb1f31a3dfe12d0e577884add
```

Se o md5 divergir, o arquivo está truncado ou corrompido: **não use**. Um
download parcial produz um ARFF que ainda parece válido e carregaria um
subconjunto das linhas sem erro algum — por isso a conferência não é opcional.

### Verificação

```bash
python experiments/resolve_datasets.py --markdown   # confere forma e alvo das 10 bases
pytest tests/test_datasets_locais.py -q             # confere o arquivo contra o YAML
```

`resolve_datasets.py` compara cada base com o bloco `expected` de
`config/datasets.yaml` e **aborta** com `esperado / obtido / diferença` se algo
divergir, em vez de corrigir em silêncio.
