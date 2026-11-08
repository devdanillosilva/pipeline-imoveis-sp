# Databricks notebook source
# MAGIC %pip install openpyxl

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 — Ingestão Bronze dos arquivos de ITBI
# MAGIC
# MAGIC Este notebook:
# MAGIC
# MAGIC - lê os arquivos de 2019 a 2025;
# MAGIC - processa apenas as abas mensais;
# MAGIC - detecta e remove cabeçalhos;
# MAGIC - aplica um schema canônico por posição;
# MAGIC - preserva a possível coluna extra 29;
# MAGIC - adiciona metadados de rastreabilidade;
# MAGIC - grava os dados em uma tabela Delta Bronze.
# MAGIC
# MAGIC Os campos de negócio são mantidos como texto nesta camada.

# COMMAND ----------

import re
from datetime import date, datetime, timezone

import pandas as pd
from openpyxl import load_workbook
from pyspark.sql import functions as F
from pyspark.sql.types import (
    IntegerType,
    StringType,
    StructField,
    StructType,
)

ITBI_VOLUME = "/Volumes/workspace/bronze/itbi_files"
TABELA_BRONZE = "workspace.bronze.itbi_transacoes_raw"
TAMANHO_LOTE = 20_000

MESES = (
    "JAN",
    "FEV",
    "MAR",
    "ABR",
    "MAI",
    "JUN",
    "JUL",
    "AGO",
    "SET",
    "OUT",
    "NOV",
    "DEZ",
)

PADRAO_ABA_MENSAL = re.compile(
    rf"^({'|'.join(MESES)})-\d{{4}}$",
    flags=re.IGNORECASE,
)

ID_LOTE_INGESTAO = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%SZ"
)

DATA_HORA_INGESTAO_UTC = datetime.now(timezone.utc).replace(
    tzinfo=None
)

print(f"Volume de origem: {ITBI_VOLUME}")
print(f"Tabela de destino: {TABELA_BRONZE}")
print(f"ID do lote: {ID_LOTE_INGESTAO}")
print(f"Tamanho dos lotes: {TAMANHO_LOTE:,}")

# COMMAND ----------

COLUNAS_BRONZE = [
    "numero_cadastro_sql",
    "nome_logradouro",
    "numero_imovel",
    "complemento",
    "bairro",
    "referencia",
    "cep",
    "natureza_transacao",
    "valor_transacao_declarado",
    "data_transacao",
    "valor_venal_referencia",
    "proporcao_transmitida_percentual",
    "valor_venal_referencia_proporcional",
    "base_calculo_adotada",
    "tipo_financiamento",
    "valor_financiado",
    "cartorio_registro",
    "matricula_imovel",
    "situacao_sql",
    "area_terreno_m2",
    "testada_m",
    "fracao_ideal",
    "area_construida_m2",
    "uso_iptu",
    "descricao_uso_iptu",
    "padrao_iptu",
    "descricao_padrao_iptu",
    "acc_iptu",
    "valor_extra_29",
]

QUANTIDADE_COLUNAS_CANONICAS = 28
QUANTIDADE_MAXIMA_COLUNAS = len(COLUNAS_BRONZE)

print(
    "Quantidade de colunas de negócio na Bronze: "
    f"{QUANTIDADE_MAXIMA_COLUNAS}"
)

# COMMAND ----------

def extrair_ano(nome_arquivo):
    resultado = re.search(r"(20\d{2})", nome_arquivo)

    if not resultado:
        raise ValueError(
            f"Não foi possível identificar o ano em {nome_arquivo}."
        )

    return int(resultado.group(1))


def aba_mensal(nome_aba):
    return bool(PADRAO_ABA_MENSAL.match(nome_aba.strip()))


def extrair_mes_aba(nome_aba):
    return nome_aba.strip().split("-")[0].upper()


def linha_eh_cabecalho(linha):
    if not linha:
        return False

    primeiro_valor = linha[0]

    if not isinstance(primeiro_valor, str):
        return False

    valor_normalizado = primeiro_valor.strip().lower()

    return (
        "cadastro" in valor_normalizado
        and "sql" in valor_normalizado
    )


def valor_para_texto(valor):
    if valor is None:
        return None

    if isinstance(valor, datetime):
        return valor.isoformat(sep=" ")

    if isinstance(valor, date):
        return valor.isoformat()

    return str(valor)


def linha_vazia(linha):
    return not any(
        valor is not None and str(valor).strip() != ""
        for valor in linha
    )

# COMMAND ----------

schema_bronze = StructType(
    [
        StructField(nome_coluna, StringType(), True)
        for nome_coluna in COLUNAS_BRONZE
    ]
    + [
        StructField("arquivo_origem", StringType(), False),
        StructField("aba_origem", StringType(), False),
        StructField("ano_arquivo", IntegerType(), False),
        StructField("mes_aba", StringType(), False),
        StructField("numero_linha_origem", IntegerType(), False),
        StructField(
            "quantidade_colunas_origem",
            IntegerType(),
            False,
        ),
        StructField("id_lote_ingestao", StringType(), False),
    ]
)

print("Schema da Bronze preparado.")

# COMMAND ----------

arquivos_volume = dbutils.fs.ls(ITBI_VOLUME)

arquivos_excel = sorted(
    [
        arquivo
        for arquivo in arquivos_volume
        if arquivo.name.lower().endswith((".xlsx", ".xlsm"))
    ],
    key=lambda arquivo: arquivo.name,
)

print(f"Arquivos encontrados: {len(arquivos_excel)}")

for arquivo in arquivos_excel:
    print(f"- {arquivo.name}")

if not arquivos_excel:
    raise FileNotFoundError(
        f"Nenhum arquivo Excel encontrado em {ITBI_VOLUME}."
    )

# COMMAND ----------

def gravar_lote(registros, primeira_gravacao):
    if not registros:
        return primeira_gravacao

    df_lote = spark.createDataFrame(
        registros,
        schema=schema_bronze,
    ).withColumn(
        "data_hora_ingestao_utc",
        F.lit(DATA_HORA_INGESTAO_UTC).cast("timestamp"),
    )

    if primeira_gravacao:
        (
            df_lote.write
            .format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .partitionBy("ano_arquivo")
            .saveAsTable(TABELA_BRONZE)
        )

        return False

    (
        df_lote.write
        .format("delta")
        .mode("append")
        .saveAsTable(TABELA_BRONZE)
    )

    return primeira_gravacao

# COMMAND ----------

# MAGIC %md
# MAGIC ## Execução da ingestão
# MAGIC
# MAGIC A primeira gravação substitui uma eventual execução anterior.
# MAGIC Os lotes seguintes são acrescentados à mesma tabela.

# COMMAND ----------

metricas_abas = []
primeira_gravacao = True
total_registros_processados = 0

for arquivo in arquivos_excel:
    caminho_arquivo = arquivo.path.replace("dbfs:", "", 1)
    ano_arquivo = extrair_ano(arquivo.name)

    print(f"\nAbrindo {arquivo.name}...")

    workbook = load_workbook(
        filename=caminho_arquivo,
        read_only=True,
        data_only=True,
    )

    abas_mensais = [
        nome_aba
        for nome_aba in workbook.sheetnames
        if aba_mensal(nome_aba)
    ]

    print(f"Abas mensais encontradas: {len(abas_mensais)}")

    for nome_aba in abas_mensais:
        worksheet = workbook[nome_aba]
        mes_aba = extrair_mes_aba(nome_aba)

        primeira_linha = tuple(
            next(
                worksheet.iter_rows(
                    min_row=1,
                    max_row=1,
                    values_only=True,
                ),
                tuple(),
            )
        )

        cabecalho_na_primeira_linha = linha_eh_cabecalho(
            primeira_linha
        )

        registros_lote = []
        registros_aba = 0
        cabecalhos_ignorados = 0
        linhas_vazias_ignoradas = 0
        maior_quantidade_colunas = 0

        print(
            f"Processando {arquivo.name} / {nome_aba} "
            f"| cabeçalho: {cabecalho_na_primeira_linha}"
        )

        for numero_linha, linha in enumerate(
            worksheet.iter_rows(values_only=True),
            start=1,
        ):
            linha = tuple(linha)
            quantidade_colunas_origem = len(linha)

            maior_quantidade_colunas = max(
                maior_quantidade_colunas,
                quantidade_colunas_origem,
            )

            if linha_vazia(linha):
                linhas_vazias_ignoradas += 1
                continue

            if linha_eh_cabecalho(linha):
                cabecalhos_ignorados += 1
                continue

            if quantidade_colunas_origem > QUANTIDADE_MAXIMA_COLUNAS:
                valores_apos_coluna_29 = linha[
                    QUANTIDADE_MAXIMA_COLUNAS:
                ]

                if not linha_vazia(valores_apos_coluna_29):
                    raise ValueError(
                        "Foram encontrados valores depois da coluna 29 "
                        f"em {arquivo.name}, aba {nome_aba}, "
                        f"linha {numero_linha}."
                    )

            valores_negocio = list(
                linha[:QUANTIDADE_MAXIMA_COLUNAS]
            )

            valores_negocio.extend(
                [None]
                * (
                    QUANTIDADE_MAXIMA_COLUNAS
                    - len(valores_negocio)
                )
            )

            valores_texto = [
                valor_para_texto(valor)
                for valor in valores_negocio
            ]

            registro = tuple(
                valores_texto
                + [
                    arquivo.name,
                    nome_aba,
                    ano_arquivo,
                    mes_aba,
                    numero_linha,
                    quantidade_colunas_origem,
                    ID_LOTE_INGESTAO,
                ]
            )

            registros_lote.append(registro)
            registros_aba += 1
            total_registros_processados += 1

            if len(registros_lote) >= TAMANHO_LOTE:
                primeira_gravacao = gravar_lote(
                    registros_lote,
                    primeira_gravacao,
                )

                registros_lote = []

        primeira_gravacao = gravar_lote(
            registros_lote,
            primeira_gravacao,
        )

        metricas_abas.append(
            {
                "arquivo": arquivo.name,
                "ano": ano_arquivo,
                "aba": nome_aba,
                "mes": mes_aba,
                "registros_gravados": registros_aba,
                "cabecalhos_ignorados": cabecalhos_ignorados,
                "linhas_vazias_ignoradas": linhas_vazias_ignoradas,
                "maior_quantidade_colunas": maior_quantidade_colunas,
            }
        )

        print(
            f"Concluído: {registros_aba:,} registros gravados."
        )

    workbook.close()

print(
    "\nTotal processado: "
    f"{total_registros_processados:,} registros."
)

# COMMAND ----------

if primeira_gravacao:
    raise RuntimeError(
        "Nenhum registro foi gravado na tabela Bronze."
    )

df_metricas = pd.DataFrame(metricas_abas).sort_values(
    by=["ano", "mes", "aba"]
)

print("Métricas da ingestão por aba:")
display(df_metricas)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validações da tabela Delta

# COMMAND ----------

df_bronze = spark.table(TABELA_BRONZE)

total_tabela_delta = df_bronze.count()

print(f"Total processado pelo Python: {total_registros_processados:,}")
print(f"Total encontrado na tabela Delta: {total_tabela_delta:,}")

if total_tabela_delta != total_registros_processados:
    raise ValueError(
        "A quantidade gravada na Delta é diferente "
        "da quantidade processada."
    )

print("Contagem da tabela validada com sucesso.")

# COMMAND ----------

print("Quantidade de registros por ano:")

display(
    df_bronze
    .groupBy("ano_arquivo")
    .agg(
        F.count("*").alias("quantidade_registros"),
        F.countDistinct("arquivo_origem").alias(
            "quantidade_arquivos"
        ),
        F.countDistinct("aba_origem").alias(
            "quantidade_abas"
        ),
    )
    .orderBy("ano_arquivo")
)

# COMMAND ----------

print("Registros com valor na coluna extra 29:")

df_coluna_extra = (
    df_bronze
    .filter(
        F.col("valor_extra_29").isNotNull()
        & (F.trim(F.col("valor_extra_29")) != "")
    )
    .select(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
        "numero_cadastro_sql",
        "acc_iptu",
        "valor_extra_29",
    )
    .orderBy(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
    )
)

display(df_coluna_extra)

quantidade_coluna_extra = df_coluna_extra.count()

print(
    "Quantidade de registros com coluna extra preenchida: "
    f"{quantidade_coluna_extra}"
)

# COMMAND ----------

print("Detalhes da tabela Delta:")

display(
    spark.sql(
        f"DESCRIBE DETAIL {TABELA_BRONZE}"
    )
)

# COMMAND ----------

print("Ingestão Bronze concluída com sucesso.")
print(f"Tabela criada: {TABELA_BRONZE}")
print(f"ID do lote: {ID_LOTE_INGESTAO}")