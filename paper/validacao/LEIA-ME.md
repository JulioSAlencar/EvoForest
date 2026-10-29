# Execuções de apoio — **não são resultado do TCC**

Tudo nesta pasta foi produzido para **validar o código e fixar o protocolo**
antes do experimento final, com orçamentos reduzidos, poucas bases ou uma
semente só. O resultado do TCC está em `results/` e só ele.

| Pasta | O que é | Orçamento | Guardar até a defesa? |
|---|---|---:|:---:|
| `calibracao/` | escolha da parametrização do GA+PSO (§II.7) | 300 | **sim** |
| `timing/` | custo por avaliação de cada base (§II.8.5) | 10 e 40 | não |
| `piloto_10bases/` | verificação de que as 9 bases carregam e rodam (§II.8.4) | 20 | não |
| `piloto/` | validações iniciais do pipeline de análise | 60 | não |
| `piloto_final/` | ensaio do protocolo real, 1 base × 1 semente | 300 | não |

**`calibracao/` é a única que vale guardar.** Se a banca perguntar "por que 4
ciclos e não 5?", a resposta está em [`calibracao/LEIA-ME.md`](calibracao/LEIA-ME.md)
e estes JSON são a prova bruta por trás daquelas tabelas. Por isso é a
única versionada no Git; as outras estão no `.gitignore`.

⚠️ **Nenhum número daqui pode ser citado como resultado.** Em especial, o
`ga_pso` não pode ser julgado pelos pilotos de orçamento 20: a configuração
calibrada custa 297 avaliações nominais e, com 20, ele nem termina a primeira
fase do GA — comporta-se como amostragem aleatória. Qualquer ranking calculado
ali é artefato do orçamento, não evidência sobre o método.

Para apagar as descartáveis (libera ~1,3 MB):

```bash
rm -rf validacao/timing validacao/piloto validacao/piloto_10bases validacao/piloto_final
```

Nenhuma delas é insubstituível — todas podem ser refeitas em minutos.
