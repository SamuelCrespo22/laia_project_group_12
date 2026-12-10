# Deployment da baseline No-Drift

## Contrato de serving

Para validar a via do leaderboard localmente, definir `NODRIFT_CLASSIFY=1`
antes de recriar `api`, com `NODRIFT_MODEL_ROOT` já configurado. Por
omissão `/classify` usa o Joblib legado. Com a opção ativa, `/health`
identifica a versão No-Drift efetivamente usada por `/classify`.

A via No-Drift associa cada instância a uma linha BTS por data, operador,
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
python -m scripts.sync_nodrift_bundle --tracking-uri http://127.0.0.1:5000 --output models/nodrift
$env:NODRIFT_MODEL_ROOT = '/app/models/nodrift'
$env:NODRIFT_BTS_HOST_DIR = (Resolve-Path data/raw).Path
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
python -m scripts.check_nodrift_compose --output data/interim/compose-smoke.json
docker compose -f docker/docker-compose.yml restart api
python -m scripts.check_nodrift_compose --restored-from data/interim/compose-smoke.json
```

Para repetir os testes de recuperação e ingestão com uma fonte local de
teste, executar `pytest tests/test_nodrift_serving.py tests/test_ingestion.py
tests/test_nodrift_temporal_audit.py tests/test_nodrift_replay.py tests/test_api.py`
no ambiente de desenvolvimento, com `NODRIFT_TEST_MODEL_ROOT` a apontar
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
python -m scripts.audit_nodrift_temporal --raw "$root/bts-original.parquet" --bundle "$root/registry-packages/tr_v" --output "$root/deployment-audit/T"
foreach ($month in '2023-07','2023-08','2023-09','2023-10','2023-11','2023-12') {
  python -m scripts.audit_nodrift_temporal --raw data/raw --bundle "$root/registry-packages/tr_v_t" --month $month --monthly-root "$root/monthly-evaluation" --output "$root/deployment-audit/$month"
  if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
```

## Deployment na VM2

Após merge no `main`, o job existente instala `compose.vm2.yml` e
`deploy_model.sh` no diretório operacional da VM2 sob `.deploy.lock`.
Se a validação da imagem falhar, repõe os ficheiros anteriores e a tag.
O caminho do cron e o alias `champion` são os mesmos.

Para uma promoção futura no registo servido pelo cron, a versão do bundle
deve ter a tag `bundle_sha256` e artefactos disponíveis no proxy MLflow.
Antes de promover, definir `NODRIFT_SMOKE_REQUEST` no `.env` com o caminho
para um JSON de `/classify` com exatamente um voo BTS publicado e único.
Confirmar escrita pelo UID 10001 no `NODRIFT_BTS_HOST_DIR` e acesso ao
arquivo e ao MLflow a partir dos containers. Preparar e aquecer as datas
do ensaio antes de promover se o cálculo frio exceder o prazo. O instalador
usa `NODRIFT_SMOKE_TIMEOUT` (30 s por omissão), confirma a versão no
healthcheck e exige uma previsão sem fallback no log sandbox. Em caso de
falha, repõe o `.env`, o Joblib e o ponteiro anterior do bundle.

Não há passo manual: o `deploy_model.sh` instala o pacote do `champion` em
`/app/models/nodrift` e escreve `NODRIFT_CLASSIFY=1` e `NODRIFT_MODEL_ROOT`
no `.env`, e o `/predict-period` usa o mesmo pacote. Os dois scripts de deploy
usam apenas o `compose.vm2.yml`; a reposição de uma imagem anterior está em
`docs/docker_packaging.md`.
