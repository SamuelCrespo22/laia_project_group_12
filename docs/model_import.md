# Importação do selected configuration no MLflow

Executar a partir da raiz do repositório, num ambiente Python 3.11 com as
dependências de `configs/model-import-requirements.txt`. A verificação das
features guardadas também usa `psutil` e `PyYAML` do projeto.
O Joblib original foi serializado com scikit-learn 1.6.1.

## Origem dos artefactos

Na pasta local ignorada `data/interim/nodrift-mlflow`, colocar:

- `study.sqlite3`, `study-inputs.json` (o `inputs.json` do estudo),
  `fold-1-total-gain.json`, `fold-2-total-gain.json` e
  `fold-2-recovered.json` (o marcador de recuperação do fold 2).
- `frozen.json`, `summary.json`, `prepared.json` e `feature_catalog.json`.
- `tr_v/` e `tr_v_t/`, cada um com `model.joblib`, `fit.json`,
  `transform.json`, `route_delay_rate.parquet` e `airline_delay_rate.parquet`.
  Colocar `test.json` em `tr_v/`. Quando disponíveis, acrescentar
  `sampling.json` e `indices.npy` dos blocos suplementares ao refit correspondente.
- Para a verificação, guardar um Parquet de `test_features` de T como
  `reference.parquet`. A importação não depende deste ficheiro.

Os argumentos `--base` e `--overlay` apontam para os ZIPs do Colab.
O pacote copia o código e a configuração do treino, a tabela de aeroportos e
o manifesto temporal. Identifica os ZIPs por SHA-256 e não inclui o Parquet
integral de treino. Usar apenas Joblib e código de fonte confiável.

## Execução local

```sh
docker compose -f docker/docker-compose.yml up -d mlflow
python -m scripts.import_colab_runs --source data/interim/nodrift-mlflow --inventory-only
python -m scripts.import_colab_runs --source data/interim/nodrift-mlflow --tracking-uri http://127.0.0.1:5000
python -m scripts.verify_colab_import --source data/interim/nodrift-mlflow --tracking-uri http://127.0.0.1:5000
```

O SQLite do Optuna é lido em modo read-only. O importador guarda o snapshot
e cria um run por trial com JSON de origem e um artefacto por fold disponível.
Cada trial usa uma identidade estável e as métricas já presentes são
verificadas antes de poderem ser reutilizadas. Executar um importador de cada
vez por servidor. Os timestamps originais ficam no JSON. Usar
`--source-timezone` apenas se o fuso de origem for conhecido.

Os refits ficam em runs separados. `tr_v` tem a avaliação em T.
`tr_v_t` contém o modelo de deployment e liga ao run de avaliação e ao
trial 66. A versão registada recebe `baseline-no-drift`. Se esse alias já
apontar para outro pacote, a importação falha sem o reatribuir.

O Compose mantém a base e os artefactos em `mlflow-data`. Para confirmar a
persistência, reiniciar apenas `mlflow`, repetir a importação e a
verificação e confirmar os mesmos IDs de runs e a mesma versão de modelo.
Não usar `docker compose down -v` para parar este ambiente.

## Execução posterior na VM1

Depois de confirmar a versão e o URL efetivo da VM1 e as permissões de
escrita, usar os mesmos comandos com `--tracking-uri` apontado para a VM1.
Também é possível fornecer `MLFLOW_TRACKING_URI` no ambiente. Usar os
mesmos artefactos de origem. O script de verificação lê o pacote pelo alias
e verifica os hashes, as classes e as probabilidades contra o Joblib de
origem sobre as mesmas features guardadas.
