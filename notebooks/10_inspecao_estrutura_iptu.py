# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 10 — Inspeção da estrutura dos arquivos IPTU
# MAGIC
# MAGIC Este notebook identifica os arquivos de IPTU,
# MAGIC abas, dimensões, colunas e amostras iniciais.

# COMMAND ----------

import csv
import os

import openpyxl

# COMMAND ----------

IPTU_VOLUME = "/Volumes/workspace/bronze/iptu_files"

print(f"Volume do IPTU: {IPTU_VOLUME}")

arquivos_volume = dbutils.fs.ls(IPTU_VOLUME)

arquivos_iptu = [
    arquivo
    for arquivo in arquivos_volume
    if not arquivo.isDir()
]

if not arquivos_iptu:
    raise FileNotFoundError(
        "Nenhum arquivo foi encontrado no volume do IPTU."
    )

print("Arquivos encontrados:")

for arquivo in sorted(
    arquivos_iptu,
    key=lambda item: item.name
):
    print(
        f"- {arquivo.name} | "
        f"{arquivo.size:,} bytes"
    )

# COMMAND ----------

def caminho_local(caminho):
    if caminho.startswith("dbfs:"):
        return caminho.replace("dbfs:", "", 1)

    return caminho


def caminho_arquivo(arquivo):
    return caminho_local(arquivo.path)


arquivos_excel = [
    arquivo
    for arquivo in arquivos_iptu
    if arquivo.name.lower().endswith(".xlsx")
]

arquivos_csv = [
    arquivo
    for arquivo in arquivos_iptu
    if arquivo.name.lower().endswith(".csv")
]

arquivos_outros = [
    arquivo
    for arquivo in arquivos_iptu
    if not arquivo.name.lower().endswith(
        (".xlsx", ".csv")
    )
]

print(f"Arquivos XLSX: {len(arquivos_excel)}")
print(f"Arquivos CSV: {len(arquivos_csv)}")

if arquivos_outros:
    print("Arquivos não processados nesta etapa:")

    for arquivo in arquivos_outros:
        print(f"- {arquivo.name}")

# COMMAND ----------

inventario_excel = []

for arquivo in sorted(
    arquivos_excel,
    key=lambda item: item.name
):
    caminho = caminho_arquivo(arquivo)

    print("\n" + "=" * 80)
    print(f"Arquivo: {arquivo.name}")
    print("=" * 80)

    workbook = openpyxl.load_workbook(
        filename=caminho,
        read_only=True,
        data_only=True
    )

    print("Abas encontradas:")

    for nome_aba in workbook.sheetnames:
        worksheet = workbook[nome_aba]

        try:
            dimensao = worksheet.calculate_dimension(
                force=True
            )
        except Exception:
            dimensao = None

        print(
            f"- {nome_aba}: "
            f"{worksheet.max_row:,} linhas e "
            f"{worksheet.max_column:,} colunas "
            f"({dimensao})"
        )

        print("Primeiras 5 linhas:")

        for numero_linha, linha in enumerate(
            worksheet.iter_rows(
                values_only=True,
                max_row=5
            ),
            start=1
        ):
            valores = tuple(linha)

            print(
                f"Linha {numero_linha}: "
                f"{valores}"
            )

        inventario_excel.append({
            "arquivo": arquivo.name,
            "aba": nome_aba,
            "linhas": worksheet.max_row,
            "colunas": worksheet.max_column,
            "dimensao": dimensao,
        })

    workbook.close()

# COMMAND ----------

def detectar_delimitador(caminho):
    with open(
        caminho,
        "r",
        encoding="utf-8-sig",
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
        return ";"


inventario_csv = []

for arquivo in sorted(
    arquivos_csv,
    key=lambda item: item.name
):
    caminho = caminho_arquivo(arquivo)

    print("\n" + "=" * 80)
    print(f"Arquivo CSV: {arquivo.name}")
    print("=" * 80)

    delimitador = detectar_delimitador(caminho)

    print(
        f"Delimitador identificado: "
        f"{repr(delimitador)}"
    )

    df_csv = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("sep", delimitador)
        .option("encoding", "UTF-8")
        .csv(caminho)
    )

    quantidade_linhas = df_csv.count()
    quantidade_colunas = len(df_csv.columns)

    print(
        f"Linhas: {quantidade_linhas:,}"
    )

    print(
        f"Colunas: {quantidade_colunas}"
    )

    print("Colunas encontradas:")

    for coluna in df_csv.columns:
        print(f"- {coluna}")

    display(df_csv.limit(5))

    inventario_csv.append({
        "arquivo": arquivo.name,
        "delimitador": delimitador,
        "linhas": quantidade_linhas,
        "colunas": quantidade_colunas,
        "nomes_colunas": str(df_csv.columns),
    })

# COMMAND ----------

print("=" * 80)
print("Resumo da inspeção do IPTU")
print("=" * 80)

print(
    f"Arquivos encontrados: "
    f"{len(arquivos_iptu)}"
)

print(
    f"Arquivos XLSX analisados: "
    f"{len(arquivos_excel)}"
)

print(
    f"Arquivos CSV analisados: "
    f"{len(arquivos_csv)}"
)

print(
    f"Abas XLSX analisadas: "
    f"{len(inventario_excel)}"
)

print("Inspeção da estrutura do IPTU concluída.")
print(
    "Use os resultados para definir o schema canônico "
    "da camada Bronze do IPTU."
)