# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 12 — Ingestão Bronze do IPTU
# MAGIC
# MAGIC Lê os arquivos CSV de 2019 a 2025,
# MAGIC padroniza os nomes das colunas e grava
# MAGIC a tabela Bronze do IPTU.

# COMMAND ----------

import csv
import re
import unicodedata
from datetime import datetime, timezone

from pyspark.sql import functions as F

# COMMAND ----------

IPTU_VOLUME = "/Volumes/workspace/bronze/iptu_files"

TABELA_BRONZE = (
    "workspace.bronze.iptu_cadastro_raw"
)

ANOS_ESPERADOS = list(range(2019, 2026))

print(f"Volume de origem: {IPTU_VOLUME}")
print(f"Tabela de destino: {TABELA_BRONZE}")

# COMMAND ----------

def caminho_local(caminho):
    if caminho.startswith("dbfs:"):
        return caminho.replace("dbfs:", "", 1)

    return caminho


def detectar_encoding(caminho):
    caminho_localizado = caminho_local(caminho)

    with open(
        caminho_localizado,
        "rb"
    ) as arquivo:
        amostra = arquivo.read(200000)

    try:
        amostra.decode("utf-8")
        return "UTF-8"

    except UnicodeDecodeError:
        return "ISO-8859-1"


def detectar_delimitador(caminho):
    caminho_localizado = caminho_local(caminho)

    with open(
        caminho_localizado,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as arquivo:
        amostra = arquivo.read(10000)

    try:
        resultado = csv.Sniffer().sniff(
            amostra,
            delimiters=";,|\t,"
        )

        return resultado.delimiter

    except Exception:
        return ","


def normalizar_nome_coluna(nome):
    nome = str(nome).strip().upper()

    nome = unicodedata.normalize(
        "NFKD",
        nome
    ).encode(
        "ASCII",
        "ignore"
    ).decode(
        "ASCII"
    )

    nome = re.sub(
        r"[^A-Z0-9]+",
        "_",
        nome
    )

    nome = re.sub(
        r"_+",
        "_",
        nome
    ).strip("_")

    return nome


def normalizar_colunas(colunas):
    nomes_finais = []
    nomes_usados = {}

    for coluna in colunas:
        nome_base = normalizar_nome_coluna(coluna)

        if nome_base not in nomes_usados:
            nomes_usados[nome_base] = 0
            nome_final = nome_base

        else:
            nomes_usados[nome_base] += 1
            nome_final = (
                f"{nome_base}_"
                f"{nomes_usados[nome_base]}"
            )

        nomes_finais.append(nome_final)

    return nomes_finais


def extrair_ano(nome_arquivo):
    resultado = re.search(
        r"(2019|2020|2021|2022|2023|2024|2025)",
        nome_arquivo
    )

    if not resultado:
        raise ValueError(
            f"Não foi possível identificar o ano "
            f"do arquivo: {nome_arquivo}"
        )

    return int(resultado.group(1))

# COMMAND ----------

arquivos_iptu = [
    arquivo
    for arquivo in dbutils.fs.ls(IPTU_VOLUME)
    if not arquivo.isDir()
    and arquivo.name.lower().endswith(".csv")
]

arquivos_iptu = sorted(
    arquivos_iptu,
    key=lambda arquivo: arquivo.name
)

if len(arquivos_iptu) != len(ANOS_ESPERADOS):
    raise ValueError(
        f"Esperados {len(ANOS_ESPERADOS)} arquivos, "
        f"mas foram encontrados {len(arquivos_iptu)}."
    )

anos_encontrados = sorted(
    [extrair_ano(arquivo.name)
     for arquivo in arquivos_iptu]
)

if anos_encontrados != ANOS_ESPERADOS:
    raise ValueError(
        f"Anos encontrados: {anos_encontrados}. "
        f"Esperados: {ANOS_ESPERADOS}."
    )

print("Arquivos validados:")

for arquivo in arquivos_iptu:
    print(
        f"- {arquivo.name} "
        f"(ano {extrair_ano(arquivo.name)})"
    )

# COMMAND ----------

data_ingestao = datetime.now(
    timezone.utc
).isoformat()

dataframes = []
contagens_origem = []

for arquivo in arquivos_iptu:
    caminho = caminho_local(arquivo.path)
    ano = extrair_ano(arquivo.name)

    encoding = detectar_encoding(arquivo.path)
    delimitador = detectar_delimitador(arquivo.path)

    print("\n" + "=" * 80)
    print(f"Lendo: {arquivo.name}")
    print(f"Ano: {ano}")
    print(f"Encoding: {encoding}")
    print(f"Delimitador: {repr(delimitador)}")
    print("=" * 80)

    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("sep", delimitador)
        .option("encoding", encoding)
        .option("quote", '"')
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .csv(caminho)
    )

    colunas_normalizadas = normalizar_colunas(
        df.columns
    )

    df = df.toDF(*colunas_normalizadas)

    quantidade_origem = df.count()

    print(
        f"Registros lidos: "
        f"{quantidade_origem:,}"
    )

    df = (
        df
        .withColumn(
            "ano_arquivo",
            F.lit(ano).cast("int")
        )
        .withColumn(
            "arquivo_origem",
            F.lit(arquivo.name)
        )
        .withColumn(
            "encoding_origem",
            F.lit(encoding)
        )
        .withColumn(
            "delimitador_origem",
            F.lit(delimitador)
        )
        .withColumn(
            "data_ingestao_utc",
            F.lit(data_ingestao)
        )
    )

    dataframes.append(df)

    contagens_origem.append({
        "arquivo": arquivo.name,
        "ano": ano,
        "registros": quantidade_origem,
        "encoding": encoding,
        "delimitador": delimitador,
    })

# COMMAND ----------

df_bronze = dataframes[0]

for df_atual in dataframes[1:]:
    df_bronze = df_bronze.unionByName(
        df_atual,
        allowMissingColumns=True
    )

# COMMAND ----------

# Escrita da tabela Bronze

(
    df_bronze.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("ano_arquivo")
    .saveAsTable(TABELA_BRONZE)
)

print(
    f"Tabela Bronze criada: "
    f"{TABELA_BRONZE}"
)

# COMMAND ----------

# Validação das contagens

total_bronze = spark.table(
    TABELA_BRONZE
).count()

total_origem = sum(
    item["registros"]
    for item in contagens_origem
)

print(
    f"Total lido dos arquivos: "
    f"{total_origem:,}"
)

print(
    f"Total gravado na Bronze: "
    f"{total_bronze:,}"
)

if total_bronze != total_origem:
    raise ValueError(
        "A contagem da Bronze não coincide "
        "com a soma dos arquivos de origem."
    )

print(
    "Contagem total da Bronze "
    "validada com sucesso."
)

# COMMAND ----------

# Validação por ano

df_contagem_ano = (
    spark.table(TABELA_BRONZE)
    .groupBy("ano_arquivo")
    .count()
    .orderBy("ano_arquivo")
)

display(df_contagem_ano)

# COMMAND ----------

# Amostra da tabela Bronze

display(
    spark.table(TABELA_BRONZE).limit(10)
)

# COMMAND ----------

print("=" * 80)
print("Ingestão Bronze do IPTU concluída com sucesso.")
print("=" * 80)
print(f"Tabela criada: {TABELA_BRONZE}")
print(f"Total de registros: {total_bronze:,}")
print(f"Particionamento: ano_arquivo")