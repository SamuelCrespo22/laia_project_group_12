# Auditoria da baseline selected configuration

## Comparação temporal

O caminho de paridade continua a escolher o predecessor por partida efetiva
e a aplicar depois a validade do resultado do predecessor. A variante em
src/features/temporal_audit.py escolhe primeiro os eventos cujo resultado já
foi disponibilizado, estritamente antes da partida efetiva do voo histórico.
Entre esses eventos toma o de partida mais recente da mesma matrícula, rejeita
empates visíveis e exige continuidade de aeroporto. Só substitui os dois lags
de atraso e as quatro medidas de turnaround que dependem dessa escolha.
Assim, um voo que já partiu mas cujo resultado está em falta não bloqueia a
escolha de um predecessor com resultado conhecido. Este comportamento é uma
hipótese experimental a aprovar se for usado em serving.

Horários e aeroportos programados são tratados como informação de horário no
replay. A matrícula final BTS aproxima uma atribuição conhecida, que o
arquivo não certifica no instante de previsão. Horas efetivas, atrasos,
resultado e até a posição de uma partida efetiva numa cadeia podem estar
indisponíveis no relógio usado para o respetivo sinal. A rotação programada
usa outra definição de predecessor. Os intervalos entre operações do
aeroporto também são vulneráveis a uma filtragem posterior à escolha do
evento anterior e ficam fora da correção quantificada.

O auditor reconstrói as colunas afetáveis em todos os voos elegíveis de T
e volta a pontuar as linhas que mudam. Aplica a diferença das duas matrizes
de confusão dessas linhas à matriz original integral, já validada.
A contagem descreve o efeito da variante em T. O teste sintético cobre o
contraexemplo que motiva a auditoria.

## Avaliação mensal e fronteiras

A política avaliada usa o último dia de serviço do mês de cada alvo como
limite do ramo global. O FL_DATE é comparado com esse limite mesmo quando
a disponibilidade ou a previsão pertencem ao dia ou mês UTC seguinte.
Os cortes por disponibilidade dentro da janela continuam os do replay.
Um pedido que atravessa meses combina os planos independentes de cada dia,
incluindo a margem inicial no mês anterior. O mês seguinte à data alvo
fica excluído por esta política. A configuração para T continua arquivada.

Os comandos abaixo usam o ambiente, o snapshot e os pacotes verificados
na fase anterior. As saídas podem ficar sob data/interim/nodrift-mlflow,
que é ignorado pelo Git.

```sh
python -m scripts.audit_feature_availability \
  --raw data/interim/nodrift-mlflow/bts-original.parquet \
  --bundle data/interim/nodrift-mlflow/registry-packages/tr_v \
  --output data/interim/nodrift-mlflow/temporal-audit

python -m scripts.evaluate_model_months \
  --bundle data/interim/nodrift-mlflow/registry-packages/tr_v_t \
  --output data/interim/nodrift-mlflow/monthly-evaluation \
  2023-07 2023-08 2023-09 2023-10 2023-11 2023-12

python -m scripts.benchmark_prediction_cache \
  --bundle data/interim/nodrift-mlflow/registry-packages/tr_v_t \
  --day 2023-07-31 --output data/interim/nodrift-mlflow/cache-benchmark.json
```

O avaliador mensal escreve probabilidades de todos os alvos por dia de
serviço, com posição no snapshot. Apenas depois de ter todos os ficheiros
de previsão do mês lê e junta os rótulos. A avaliação usa apenas voos
elegíveis, com o mesmo filtro de resultados disponível em T. Os ficheiros
evaluation.json guardam as duas distribuições de classes, as métricas e
a matriz de confusão. O argumento --evaluate-only repete só a junção.

## Reutilização diária

O ensaio em memória mede a criação da matriz diária e compara pedidos
diretos com a consulta da mesma matriz já materializada. O cache
experimental reutiliza apenas o cálculo e volta a executar o scorer.
Numa integração, a chave precisa do dia de serviço, hashes das partições
relevantes, versão do pacote e política, versão do código de features e
referência dos fusos. A revisão do mês anterior invalida também as
entradas do mês seguinte que usam essas partições.

O componente de ingestão confirmado no repositório é a operação mensal
de scripts/ingest_bts.py. O planeador pode pedir os pares ano/mês em
falta a esse mesmo componente, com validação e publicação atómica do
Parquet e coordenação da atualização do manifesto. A localização de uma
interface adicional nas VMs requer verificação a partir da rede DEI.
