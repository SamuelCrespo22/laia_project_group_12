# Deployment da baseline selected configuration

## Contrato de serving

Para validar a via do leaderboard localmente, definir `PERIOD_CLASSIFY=1`
antes de recriar `api`, com `PERIOD_MODEL_ROOT` já configurado. Por
omissão `/classify` usa o Joblib legado. Com a opção ativa, `/health`
identifica a versão selected configuration efetivamente usada por `/classify`.

A via selected configuration associa cada instância a uma linha BTS por data, operador,
origem, destino e hora de partida programada. Usa também o número de voo
quando fornecido. Partilha a ingestão, a matriz diária e o relógio de
previsão de `/predict-period`. Uma correspondência ausente ou ambígua,
um relógio inválido ou a falta de histórico dá a classe de fallback
nessa posição. Uma partição mensal ainda não publicada permanece
indisponível. Validar o calendário das rondas e a latência antes de ativar
a opção no deployment do leaderboard.

A API mantém o modelo e o contrato do leaderboard em /classify. O
POST /predict-period é uma via separada para a baseline em BTS publicado.
Recebe datas de serviço inclusivas, os filtros opcionais carrier, origin
e destination, e allow_partial, que por omissão é false. O limite de
dias é configurável. O primeiro dia suportado é a data do corte do pacote.

A resposta inclui a versão numérica do modelo, a versão do feature
engineering nodrift-visible-v1, a política service-month-end-v1, cobertura
por dia, hashes do snapshot, posição da linha dentro do dia e probabilidades
por classe. Uma linha sem relógio válido tem prediction e probabilities
nulos e o motivo prediction_clock_missing. A posição é estável no snapshot
e não é uma chave global BTS. Com cobertura parcial autorizada, a resposta
200 declara status partial e identifica as datas indisponíveis. Sem cobertura
utilizável ou com cobertura parcial recusada, a API devolve 424 para falta
de dados ou 503 para uma falha que admite nova tentativa.

Todos os dias usam o fim do próprio mês de serviço no ramo global. O
planeador lê o mês alvo e o anterior, usando o ingestor mensal original
para partições em falta ou inválidas. O download oficial, a validação e
o formato Parquet são partilhados com o CLI. A API e o CLI devem usar
o mesmo diretório com lock de arquivo. As partições existentes são
verificadas pelo SHA-256 do manifesto. A primeira publicação passa pela
validação do esquema, tipos, valores e contagem.

O cache persistente guarda uma matriz e os identificadores por dia. A
versão e o hash do pacote, o código e a semântica das features, a política
temporal e os hashes BTS invalidam entradas antigas automaticamente.
Os vocabulários, as taxas e o calendário de preparação permanecem
congelados no pacote. A LRU em RAM tem um orçamento em bytes, de 64 MiB
por omissão. O RSS durante uma construção inclui o histórico lido e é
superior a esse orçamento. A escrita é atómica e um ficheiro de cache
ilegível é reconstruído na leitura seguinte. Manter o volume durante
os reinícios. O disco contém até um ficheiro por dia processado e deve
ser dimensionado para o intervalo a conservar.

O replay original continua a opção por omissão da biblioteca. O serving
ativa explicitamente a variante que determina o predecessor de aeronave
entre resultados visíveis antes da partida efetiva histórica e calcula
intervalos entre operações já visíveis à disponibilidade do evento de
referência. Horas efetivas e disponibilidade continuam a ser reconstruídas
a partir de BTS. A matrícula final é a aproximação usada no replay, pelo
que a validação não certifica disponibilidades reais em operação.

## Execução local

Usar Python com as dependências da fase 1 para os scripts no host. A imagem
de serving instala as versões de inferência, incluindo XGBoost CPU 3.2.0
e scikit-learn 1.6.1. Colocar o artefacto existente do leaderboard em
models/model.joblib, ou usar SERVING_MODELS_HOST_DIR para apontar para
outro diretório que o contenha. Com PowerShell na raiz do repositório:

```powershell
docker compose -f docker/docker-compose.yml up -d mlflow
python -m scripts.sync_model_bundle --tracking-uri http://127.0.0.1:5000 --output models/nodrift
$env:PERIOD_MODEL_ROOT = '/app/models/bundles'
$env:BTS_ARCHIVE_HOST_DIR = (Resolve-Path data/raw).Path
docker compose -f docker/docker-compose.yml up -d --build api
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict-period -Method Post `
  -ContentType application/json `
  -Body '{"start_date":"2023-07-31","end_date":"2023-07-31","origin":"JFK","carrier":"AA"}'
```

O primeiro pedido constrói a matriz diária e os seguintes podem usar RAM
ou disco. Repetir depois de reiniciar api para confirmar o uso do disco.
O teste HTTP abaixo compara previsões simultâneas, cache quente, resposta
de `/classify` e a recuperação da mesma matriz após reiniciar a API.

```powershell
python -m scripts.check_serving_compose --output data/interim/compose-smoke.json
docker compose -f docker/docker-compose.yml restart api
python -m scripts.check_serving_compose --restored-from data/interim/compose-smoke.json
```

Para repetir os testes de recuperação e ingestão com uma fonte local de
teste, executar `pytest tests/test_period_serving.py tests/test_ingestion.py
tests/test_temporal_audit.py tests/test_feature_replay.py tests/test_api.py`
no ambiente de desenvolvimento, com `TEST_MODEL_ROOT` a apontar
para o diretório que contém `model.joblib` e `nodrift/current.json`.
O teste de fluxo usa um ZIP de teste no ponto de download e executa o
conversor BTS, o cache e as previsões com o pacote congelado.

O script de sincronização usa apenas leituras do Registry e do proxy de
artefactos MLflow. Verifica todos os hashes antes de publicar a referência
local current.json. Uma mudança do pacote ativo requer reiniciar a API.

## Auditoria da semântica corrigida

O replay original serve de controlo. Para T, usar o refit Tr+V e o
snapshot BTS original. Para julho a dezembro, usar o refit Tr+V+T e as
probabilidades do replay mensal de referência sobre as mesmas partições.
O auditor guarda checkpoints diários e produz `summary.json` quando
conclui toda a cobertura do período. Os argumentos `--start` e `--end`
permitem executar intervalos disjuntos no mesmo diretório de saída.

| Colunas selecionadas | Recortes presentes no pacote | Relógio do evento |
| --- | --- | --- |
| `O__interdeparture_time` (2) | `24h/1h`, `6h/1h` | Partida efetiva e disponibilidade da partida |
| `D__interarrival_time` (3) | `24h/1h`, `6h/1h`, `24h/24h` | Chegada efetiva e disponibilidade da chegada |
| `A_origin_from_airport__time_since_last_operation` (2) | `24h/1h`, `6h/1h` | Partida ou chegada efetiva e disponibilidade dessa operação |

O código original escolhia primeiro o vizinho pela hora efetiva. Uma
operação anterior divulgada mais tarde podia ocultar outra já disponível.
Isto pode acontecer numa partida antecipada, cuja disponibilidade
reconstruída só começa à hora programada mais a latência configurada.
A variante procura a última hora efetiva estritamente anterior que já
está disponível ao fechar a observação atual. Eventos com a mesma hora
efetiva representam um único instante para esta procura. Na cadeia de
aeronave, a chegada do predecessor tem de estar disponível estritamente
antes da partida histórica e os aeroportos têm de coincidir. Os horários
programados continuam a entrar no cálculo de turnaround. A associação a
um voo anterior exige a evidência operacional definida por essa regra.

```powershell
$root = 'data/interim/nodrift-mlflow'
python -m scripts.audit_feature_availability --raw "$root/bts-original.parquet" --bundle "$root/registry-packages/tr_v" --output "$root/deployment-audit/T"
foreach ($month in '2023-07','2023-08','2023-09','2023-10','2023-11','2023-12') {
  python -m scripts.audit_feature_availability --raw data/raw --bundle "$root/registry-packages/tr_v_t" --month $month --monthly-root "$root/monthly-evaluation" --output "$root/deployment-audit/$month"
  if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
```

## Deployment futuro com os Compose existentes

Após merge no `main`, o job existente instala `compose.vm2.yml` e
`deploy_model.sh` no diretório operacional da VM2 sob `.deploy.lock`.
Se a validação da imagem falhar, repõe os ficheiros anteriores e a tag.
O caminho do cron e o alias `champion` são os mesmos.

Para uma promoção futura no registo servido pelo cron, a versão do bundle
deve ter a tag `bundle_sha256` e artefactos disponíveis no proxy MLflow.
Antes de promover, definir `MODEL_SMOKE_REQUEST` no `.env` com o caminho
para um JSON de `/classify` com exatamente um voo BTS publicado e único.
Confirmar escrita pelo UID 10001 no `BTS_ARCHIVE_HOST_DIR` e acesso ao
arquivo e ao MLflow a partir dos containers. Preparar e aquecer as datas
do ensaio antes de promover se o cálculo frio exceder o prazo. O instalador
usa `MODEL_SMOKE_TIMEOUT` (30 s por omissão), confirma a versão no
healthcheck e exige uma previsão sem fallback no log sandbox. Em caso de
falha, repõe o `.env`, o Joblib e o ponteiro anterior do bundle.

Os comandos abaixo correspondem à ativação manual por período, quando a
baseline ainda é consumida pelo alias independente `baseline-no-drift`.

Executar os passos abaixo no ambiente de operação, a partir de uma
sessão já autorizada. Identificar os caminhos absolutos existentes, a
imagem de serving construída com esta revisão e o endereço efetivo do
Tracking Server a partir do host que vai sincronizar. O pacote registado
tem de estar disponível pelo proxy de artefactos MLflow.

```sh
export MLFLOW_TRACKING_URI='<URL real do MLflow acessível a partir da VM2>'
export IMAGE_TAG='<tag da imagem de serving que contém esta revisão>'
export MODEL_BUNDLE_HOST_DIR='<diretório absoluto para pacotes verificados>'
export BTS_ARCHIVE_HOST_DIR='<diretório absoluto e gravável do arquivo BTS>'
python -m scripts.sync_model_bundle --output "$MODEL_BUNDLE_HOST_DIR"
docker compose -f docker/compose.vm2.yml -f docker/compose.replay.yml config --quiet
docker compose -f docker/compose.vm2.yml -f docker/compose.replay.yml pull api
docker compose -f docker/compose.vm2.yml -f docker/compose.replay.yml up -d --no-deps api
curl --fail-with-body http://127.0.0.1:8000/health
curl --fail-with-body -H 'Content-Type: application/json' \
  --data '{"start_date":"2023-07-31","end_date":"2023-07-31","origin":"JFK","carrier":"AA"}' \
  http://127.0.0.1:8000/predict-period
```

O Python que corre o sincronizador precisa de requests, filelock e das
dependências de serving, ou pode ser executado com a mesma imagem num
container transitório com acesso ao Tracking Server e mount gravável do
diretório de pacotes. Preservar os mounts e portas do Compose base
efetivamente usado. Confirmar escrita do UID 10001 no arquivo BTS e no
volume de cache; o container só lê o pacote. Se houver um ingestor
externo nas VMs, confirmar como publica o Parquet e o manifesto e
coordenar os writers antes de ativar a ingestão da API.

Para rollback, usar um current.json anterior que aponte para um pacote
ainda verificado e reiniciar api. Conservar o pacote anterior durante
a validação. Os aliases do Registry são somente lidos por este fluxo.
Para desativar a via por período, usar o Compose base com a mesma
identidade de projeto e a imagem anterior verificada:

```sh
IMAGE_TAG='<tag anterior verificada>' docker compose -f docker/compose.vm2.yml up -d --no-deps --force-recreate api
```
