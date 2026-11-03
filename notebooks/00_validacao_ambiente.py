# Databricks notebook source
# MAGIC %md
# MAGIC # 00 — Validação do ambiente
# MAGIC
# MAGIC Este notebook verifica se os arquivos de ITBI estão disponíveis
# MAGIC no volume da camada Bronze.

# COMMAND ----------

ITBI_VOLUME = "/Volumes/workspace/bronze/itbi_files"
ANOS_ESPERADOS = list(range(2019, 2026))

print(f"Volume do ITBI: {ITBI_VOLUME}")
print(f"Anos esperados: {ANOS_ESPERADOS}")

# COMMAND ----------

arquivos = dbutils.fs.ls(ITBI_VOLUME)  # noqa: F821

assert arquivos, (
    f"Nenhum arquivo foi encontrado no volume {ITBI_VOLUME}. "
    "Verifique se o upload foi concluído."
)

registros = [
    (
        arquivo.name,
        arquivo.path,
        arquivo.size,
        round(arquivo.size / (1024**2), 2),
    )
    for arquivo in arquivos
]

df_arquivos = spark.createDataFrame(  # noqa: F821
    registros,
    [
        "arquivo",
        "caminho",
        "tamanho_bytes",
        "tamanho_mb",
    ],
)

display(df_arquivos.orderBy("arquivo"))  # noqa: F821

# COMMAND ----------

nomes_arquivos = [arquivo.name.lower() for arquivo in arquivos]

anos_nao_encontrados = [
    ano
    for ano in ANOS_ESPERADOS
    if not any(str(ano) in nome for nome in nomes_arquivos)
]

arquivos_invalidos = [
    arquivo.name
    for arquivo in arquivos
    if not arquivo.name.lower().endswith((".xlsx", ".xls"))
]

print(f"Quantidade de arquivos encontrados: {len(arquivos)}")
print(f"Anos não identificados nos nomes: {anos_nao_encontrados}")
print(f"Arquivos com extensão inesperada: {arquivos_invalidos}")

# COMMAND ----------

assert not anos_nao_encontrados, (
    "Existem anos sem arquivo identificado: "
    f"{anos_nao_encontrados}"
)

assert not arquivos_invalidos, (
    "Foram encontrados arquivos com extensão inesperada: "
    f"{arquivos_invalidos}"
)

print("Validação concluída: os arquivos esperados estão disponíveis.")