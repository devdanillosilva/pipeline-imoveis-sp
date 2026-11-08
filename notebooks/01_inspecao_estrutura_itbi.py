# Databricks notebook source
# MAGIC %pip install openpyxl

# COMMAND ----------

# MAGIC %md
# MAGIC # 01 — Inspeção da estrutura dos arquivos de ITBI
# MAGIC
# MAGIC Este notebook inspeciona a estrutura do arquivo de ITBI de 2024.
# MAGIC
# MAGIC O objetivo é identificar:
# MAGIC - as abas existentes;
# MAGIC - a quantidade de linhas e colunas;
# MAGIC - as primeiras linhas de cada aba;
# MAGIC - onde começa efetivamente a tabela de dados.

# COMMAND ----------

from openpyxl import load_workbook

ITBI_VOLUME = "/Volumes/workspace/bronze/itbi_files"
ANO_INSPECAO = "2024"

print(f"Volume do ITBI: {ITBI_VOLUME}")
print(f"Ano selecionado para inspeção: {ANO_INSPECAO}")

# COMMAND ----------

arquivos_volume = dbutils.fs.ls(ITBI_VOLUME)

arquivos_ano = [
    arquivo
    for arquivo in arquivos_volume
    if ANO_INSPECAO in arquivo.name
    and arquivo.name.lower().endswith((".xlsx", ".xlsm"))
]

print("Arquivos encontrados para inspeção:")

for arquivo in arquivos_ano:
    print(f"- {arquivo.name}")

if not arquivos_ano:
    raise FileNotFoundError(
        f"Nenhum arquivo Excel do ano de {ANO_INSPECAO} foi encontrado."
    )

if len(arquivos_ano) > 1:
    print(
        f"Atenção: foram encontrados {len(arquivos_ano)} arquivos. "
        "O primeiro será utilizado."
    )

caminho_arquivo = arquivos_ano[0].path.replace("dbfs:", "", 1)

print(f"\nArquivo selecionado: {caminho_arquivo}")

# COMMAND ----------

workbook = load_workbook(
    filename=caminho_arquivo,
    read_only=True,
    data_only=True
)

print("Abas encontradas no arquivo:")

for nome_aba in workbook.sheetnames:
    print(f"- {nome_aba}")

# COMMAND ----------

print("Dimensões das abas:")

for nome_aba in workbook.sheetnames:
    worksheet = workbook[nome_aba]

    dimensao = worksheet.calculate_dimension(force=True)

    print(
        f"- {nome_aba}: "
        f"{worksheet.max_row} linhas e "
        f"{worksheet.max_column} colunas "
        f"({dimensao})"
    )

# COMMAND ----------

primeira_aba = workbook[workbook.sheetnames[0]]

print(f"Primeiras 12 linhas da aba: {primeira_aba.title}\n")

for numero_linha, valores in enumerate(
    primeira_aba.iter_rows(
        min_row=1,
        max_row=12,
        values_only=True
    ),
    start=1
):
    print(f"Linha {numero_linha}: {valores}")

# COMMAND ----------

print("Amostra das primeiras 5 linhas de todas as abas:\n")

for nome_aba in workbook.sheetnames:
    worksheet = workbook[nome_aba]

    print(f"\n--- Aba: {nome_aba} ---")

    for numero_linha, valores in enumerate(
        worksheet.iter_rows(
            min_row=1,
            max_row=5,
            values_only=True
        ),
        start=1
    ):
        print(f"Linha {numero_linha}: {valores}")

# COMMAND ----------

workbook.close()

print("Inspeção concluída com sucesso.")
print(
    "Use os resultados para identificar o cabeçalho, "
    "as colunas e a linha inicial dos dados."
)