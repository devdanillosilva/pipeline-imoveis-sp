# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 10 — Coleta PTU/IPTU via API do GeoSampa
# MAGIC
# MAGIC Coleta cadastral pública da camada geoportal:lote_cidadao.
# MAGIC Os dados serão armazenados na camada Bronze.

# COMMAND ----------

import json
import time
from datetime import datetime, timezone

import requests
from pyspark.sql import types as T

# COMMAND ----------

WFS_URL = (
    "https://wfs.geosampa.prefeitura.sp.gov.br/"
    "geoserver/geoportal/wfs"
)

CAMADA_WFS = "geoportal:lote_cidadao"
TABELA_BRONZE = "workspace.bronze.ptu_lotes_raw"
VOLUME_BRONZE = "/Volumes/workspace/bronze/ptu_files"

TAMANHO_PAGINA = 5000

COLUNAS_API = [
    "cd_identificador",
    "cd_identificador_original_lote",
    "cd_setor_fiscal",
    "cd_quadra_fiscal",
    "cd_subquadra_fiscal",
    "cd_lote",
    "cd_logradouro",
    "nm_logradouro_completo",
    "cd_numero_porta",
    "tx_complemento_endereco",
    "tx_situ_lote",
    "cd_tipo_uso_imovel",
    "dc_tipo_uso_imovel",
    "qt_area_terreno",
    "qt_area_construida",
]

print(f"Endpoint: {WFS_URL}")
print(f"Camada: {CAMADA_WFS}")
print(f"Tabela de destino: {TABELA_BRONZE}")

# COMMAND ----------

# Teste inicial da API
parametros_teste = {
    "service": "WFS",
    "version": "2.0.0",
    "request": "GetFeature",
    "typeNames": CAMADA_WFS,
    "outputFormat": "application/json",
    "count": 1,
    "propertyName": ",".join(COLUNAS_API),
}

resposta = requests.get(
    WFS_URL,
    params=parametros_teste,
    timeout=120,
)

resposta.raise_for_status()

amostra = resposta.json()

print("API respondeu com sucesso.")
print(f"Total informado pela API: {amostra.get('numberMatched')}")
print(f"Registros retornados no teste: {amostra.get('numberReturned')}")

if not amostra.get("features"):
    raise ValueError("A API não retornou nenhuma feição.")

print("Propriedades da primeira feição:")
print(amostra["features"][0]["properties"])

# COMMAND ----------

# Schema bruto: os campos são mantidos como texto na Bronze.
# A tipagem será feita posteriormente na Silver.

schema_bronze = T.StructType([
    T.StructField(coluna, T.StringType(), True)
    for coluna in COLUNAS_API
] + [
    T.StructField("fonte_api", T.StringType(), False),
    T.StructField("camada_api", T.StringType(), False),
    T.StructField("pagina_api", T.IntegerType(), False),
    T.StructField("coletado_em_utc", T.StringType(), False),
])

dbutils.fs.mkdirs(VOLUME_BRONZE)

# COMMAND ----------

def consultar_pagina(start_index: int, count: int = TAMANHO_PAGINA):
    parametros = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": CAMADA_WFS,
        "outputFormat": "application/json",
        "startIndex": start_index,
        "count": count,
        "propertyName": ",".join(COLUNAS_API),
    }

    ultima_excecao = None

    for tentativa in range(1, 4):
        try:
            resposta = requests.get(
                WFS_URL,
                params=parametros,
                timeout=180,
            )

            resposta.raise_for_status()
            return resposta.json()

        except Exception as erro:
            ultima_excecao = erro
            print(
                f"Falha na tentativa {tentativa} "
                f"para startIndex={start_index}: {erro}"
            )
            time.sleep(5 * tentativa)

    raise RuntimeError(
        f"Não foi possível consultar startIndex={start_index}"
    ) from ultima_excecao

# COMMAND ----------

# Primeira página completa
primeira_pagina = consultar_pagina(0)

total_api = (
    primeira_pagina.get("numberMatched")
    or primeira_pagina.get("totalFeatures")
)

if not total_api:
    raise ValueError("A API não informou o total de registros.")

print(f"Total esperado segundo a API: {total_api:,}")

# A tabela será recriada nesta execução.
spark.sql(f"DROP TABLE IF EXISTS {TABELA_BRONZE}")

# COMMAND ----------

total_processado = 0
pagina = 0
start_index = 0
data_coleta = datetime.now(timezone.utc).isoformat()

while start_index < total_api:

    if start_index == 0:
        pagina_json = primeira_pagina
    else:
        pagina_json = consultar_pagina(start_index)

    features = pagina_json.get("features", [])

    if not features:
        print(
            f"Nenhum registro retornado em startIndex={start_index}. "
            "Encerrando coleta."
        )
        break

    registros = []

    for feature in features:
        propriedades = feature.get("properties", {}) or {}

        registro = {
            coluna: (
                None
                if propriedades.get(coluna) is None
                else str(propriedades.get(coluna))
            )
            for coluna in COLUNAS_API
        }

        registro["fonte_api"] = "GeoSampa"
        registro["camada_api"] = CAMADA_WFS
        registro["pagina_api"] = pagina
        registro["coletado_em_utc"] = data_coleta

        registros.append(registro)

    df_pagina = spark.createDataFrame(
        registros,
        schema=schema_bronze,
    )

    modo_escrita = "overwrite" if total_processado == 0 else "append"

    (
        df_pagina.write
        .format("delta")
        .mode(modo_escrita)
        .option("mergeSchema", "true")
        .saveAsTable(TABELA_BRONZE)
    )

    quantidade_pagina = len(registros)
    total_processado += quantidade_pagina
    pagina += 1
    start_index += quantidade_pagina

    print(
        f"Página {pagina}: {quantidade_pagina:,} registros | "
        f"Total processado: {total_processado:,} / {total_api:,}"
    )

    if quantidade_pagina < TAMANHO_PAGINA:
        print("Última página identificada.")
        break

# COMMAND ----------

total_tabela = spark.table(TABELA_BRONZE).count()

print(f"Total processado pelo Python: {total_processado:,}")
print(f"Total gravado na Bronze: {total_tabela:,}")

if total_tabela != total_processado:
    raise ValueError(
        "A quantidade gravada na tabela é diferente "
        "da quantidade processada."
    )

print("Coleta PTU concluída com sucesso.")
print(f"Tabela criada: {TABELA_BRONZE}")

# COMMAND ----------

display(
    spark.table(TABELA_BRONZE).limit(10)
)