# Validação do replay selected configuration

O replay recebe um snapshot BTS com cobertura completa dos recortes solicitados.
Os índices de alvo referem-se à ordem das linhas do dia de serviço nesse
snapshot. A seleção de alvos não filtra as observações. A validação de T
aplica o filtro de elegibilidade do treino apenas ao conjunto avaliado.

`Replay.from_package(source, bundle)` lê a preparação, o catálogo, as
features e os aeroportos do pacote MLflow já verificado. O argumento
`future_block_end` recebe uma função que devolve um dia de serviço. Após
o último limite arquivado, a ausência dessa função gera um erro explícito.
`FrozenTransform.from_package(bundle)` usa a ordem, os vocabulários, as
duas tabelas de taxas e o corte do refit desse pacote.

## Executar a validação

Usar as dependências validadas da fase 1, incluindo scikit-learn 1.6.1 e
XGBoost 3.2.0. Extrair o Parquet BTS sem features das entradas de
`data/processed/runs` em `laia-nodrift-incremental-colab.zip`.
O comando verifica o hash desse Parquet e o da tabela de aeroportos contra
`prepared.json`. `reference.parquet`, de 30 de junho de 2023, é usado
como referência após reconstruir as features. Outras referências podem ser
guardadas como `references/AAAA-MM-DD.parquet` na pasta da origem.

```sh
python -m scripts.validate_feature_replay \
  --source data/interim/nodrift-mlflow \
  --raw data/interim/nodrift-mlflow/bts-original.parquet \
  --report data/interim/nodrift-mlflow/replay-reference-report.json
```

Adicionar `--full-t` para reconstruir todo o intervalo original e comparar
a matriz de confusão e o Macro-F1 de Tr+V. Para repartir a execução, usar
`--start` e `--end` inclusivos, ambos dentro de T, e um relatório por
processo. Usar `--merge-shards RELATORIO_A RELATORIO_B` com o mesmo
`--source` para validar a cobertura, somar as matrizes e calcular o Macro-F1.
Os relatórios indicam o último dia processado e se a execução terminou.

Os tempos distinguem leitura e cálculo das features em conjunto,
transformação da matriz e scoring. O RSS é o pico observado do processo,
incluindo o modelo e as bibliotecas. O volume de DataFrame lido é o tamanho
lógico estimado dos dados materializados. O contador de leitura do processo
inclui a verificação adicional e não representa bytes físicos de disco.

## Limite da prova temporal

O teste com um voo de 30 de junho compara matriz e previsões individuais
com o lote e perturba voos futuros inelegíveis no caso observado.
`test_original_aircraft_predecessor_can_depend_on_an_unavailable_record`
reproduz um contraexemplo na lógica original. Uma alteração na partida
efetiva de um registo ainda indisponível pode mudar a ordem do predecessor
e apagar o lag de um voo histórico já observável. A implementação conserva
essa semântica para paridade. Uma regra revista requer validação de
features, previsões e das implicações para o modelo congelado antes de
integrar o replay na API.
