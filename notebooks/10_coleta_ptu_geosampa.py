# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 10 — Coleta PTU/IPTU via API do GeoSampa

# COMMAND ----------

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

# Reduzido para evitar timeout da API
TAMANHO_PAGINA = 1000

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
print(f"Tabela destino: {TABELA_BRONZE}")

# COMMAND ----------

# Função de consulta com timeout maior e tentativas automáticas

def consultar_pagina(
    start_index: int,
    count: int = TAMANHO_PAGINA
):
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

    for tentativa in range(1, 6):
        try:
            print(
                f"Consultando startIndex={start_index} "
                f"(tentativa {tentativa}/5)..."
            )

            resposta = requests.get(
                WFS_URL,
                params=parametros,
                timeout=(30, 300),
            )

            resposta.raise_for_status()

            dados = resposta.json()

            print(
                f"Resposta recebida: "
                f"{dados.get('numberReturned', 0)} registros"
            )

            return dados

        except requests.exceptions.ReadTimeout as erro:
            ultima_excecao = erro

            print(
                "A API demorou para responder. "
                "Nova tentativa em alguns segundos."
            )

            time.sleep(15 * tentativa)

        except requests.exceptions.RequestException as erro:
            ultima_excecao = erro

            print(f"Erro de conexão com a API: {erro}")
            time.sleep(15 * tentativa)

        except Exception as erro:
            ultima_excecao = erro

            print(f"Erro inesperado: {erro}")
            time.sleep(15 * tentativa)

    raise RuntimeError(
        f"Não foi possível consultar startIndex={start_index} "
        "após cinco tentativas."
    ) from ultima_excecao

# COMMAND ----------

# Teste leve da API usando somente duas colunas

parametros_teste = {
    "service": "WFS",
    "version": "2.0.0",
    "request": "GetFeature",
    "typeNames": CAMADA_WFS,
    "outputFormat": "application/json",
    "count": 1,
    "propertyName": (
        "cd_identificador,"
        "nm_logradouro_completo"
    ),
}

resposta_teste = requests.get(
    WFS_URL,
    params=parametros_teste,
    timeout=(30, 300),
)

resposta_teste.raise_for_status()

dados_teste = resposta_teste.json()

print("API respondeu com sucesso.")
print(f"Total informado pela API: {dados_teste.get('numberMatched')}")
print(f"Registros do teste: {dados_teste.get('numberReturned')}")

if not dados_teste.get("features"):
    raise ValueError(
        "A API respondeu, mas não retornou nenhuma feição."
    )

print("Amostra recebida:")
print(dados_teste["features"][0]["properties"])

# COMMAND ----------

# Schema bruto da Bronze.
# Os campos ficam como texto para preservar a origem.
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

# Primeira consulta completa

primeira_pagina = consultar_pagina(
    start_index=0,
    count=TAMANHO_PAGINA
)

total_api = (
    primeira_pagina.get("numberMatched")
    or primeira_pagina.get("totalFeatures")
)

if not total_api:
    raise ValueError(
        "A API não informou a quantidade total de registros."
    )

print(f"Total esperado pela API: {int(total_api):,}")

# A tabela será recriada somente depois do teste da API
spark.sql(f"DROP TABLE IF EXISTS {TABELA_BRONZE}")

# COMMAND ----------

total_processado = 0
pagina = 0
start_index = 0

data_coleta = datetime.now(
    timezone.utc
).isoformat()

while start_index < total_api:

    if start_index == 0:
        dados_pagina = primeira_pagina
    else:
        dados_pagina = consultar_pagina(
            start_index=start_index,
            count=TAMANHO_PAGINA
        )

    features = dados_pagina.get("features", [])

    if not features:
        print(
            f"Nenhum registro retornado em "
            f"startIndex={start_index}."
        )
        break

    registros = []

    for feature in features:
        propriedades = feature.get(
            "properties",
            {}
        ) or {}

        registro = {}

        for coluna in COLUNAS_API:
            valor = propriedades.get(coluna)

            registro[coluna] = (
                None
                if valor is None
                else str(valor)
            )

        registro["fonte_api"] = "GeoSampa"
        registro["camada_api"] = CAMADA_WFS
        registro["pagina_api"] = pagina
        registro["coletado_em_utc"] = data_coleta

        registros.append(registro)

    df_pagina = spark.createDataFrame(
        registros,
        schema=schema_bronze
    )

    modo_escrita = (
        "overwrite"
        if total_processado == 0
        else "append"
    )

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
        f"Página {pagina}: "
        f"{quantidade_pagina:,} registros | "
        f"Total processado: "
        f"{total_processado:,} / "
        f"{int(total_api):,}"
    )

    if quantidade_pagina < TAMANHO_PAGINA:
        print("Última página identificada.")
        break

# COMMAND ----------

total_tabela = spark.table(
    TABELA_BRONZE
).count()

print(
    f"Total processado pelo Python: "
    f"{total_processado:,}"
)

print(
    f"Total gravado na Bronze: "
    f"{total_tabela:,}"
)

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