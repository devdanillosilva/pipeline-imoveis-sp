# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 11 — Inventário de schemas do IPTU
# MAGIC
# MAGIC Compara os arquivos de IPTU de 2019 a 2025,
# MAGIC identifica diferenças de encoding, colunas, formatos
# MAGIC e define o schema canônico da camada Bronze.

# COMMAND ----------

import csv
import re
import unicodedata

from pyspark.sql import functions as F

# COMMAND ----------

IPTU_VOLUME = "/Volumes/workspace/bronze/iptu_files"

TABELA_INVENTARIO = (
    "workspace.bronze.inventario_schemas_iptu"
)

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

print(
    f"Arquivos CSV encontrados: "
    f"{len(arquivos_iptu)}"
)

for arquivo in arquivos_iptu:
    print(f"- {arquivo.name}")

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
    resultado = []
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

        resultado.append(nome_final)

    return resultado

# COMMAND ----------

inventario = []
colunas_por_arquivo = {}
amostras_por_arquivo = {}

for arquivo in arquivos_iptu:
    caminho = caminho_local(arquivo.path)

    encoding = detectar_encoding(arquivo.path)
    delimitador = detectar_delimitador(arquivo.path)

    print("\n" + "=" * 80)
    print(f"Arquivo: {arquivo.name}")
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
        .csv(caminho)
    )

    quantidade_linhas = df.count()
    quantidade_colunas = len(df.columns)

    colunas_originais = df.columns
    colunas_normalizadas = normalizar_colunas(
        colunas_originais
    )

    colunas_por_arquivo[arquivo.name] = (
        colunas_normalizadas
    )

    amostra = (
        df.limit(3)
        .toPandas()
        .to_dict("records")
    )

    amostras_por_arquivo[arquivo.name] = str(
        amostra
    )

    print(
        f"Linhas: {quantidade_linhas:,}"
    )

    print(
        f"Colunas: {quantidade_colunas}"
    )

    print("Mapeamento das colunas:")

    for original, normalizada in zip(
        colunas_originais,
        colunas_normalizadas
    ):
        print(
            f"- {original} -> {normalizada}"
        )

    inventario.append({
        "arquivo": arquivo.name,
        "encoding": encoding,
        "delimitador": delimitador,
        "quantidade_linhas": quantidade_linhas,
        "quantidade_colunas": quantidade_colunas,
        "colunas_originais": str(
            colunas_originais
        ),
        "colunas_normalizadas": str(
            colunas_normalizadas
        ),
        "amostra": str(amostra),
    })

# COMMAND ----------

df_inventario = spark.createDataFrame(
    inventario
)

(
    df_inventario.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_INVENTARIO)
)

print(
    f"Tabela de inventário criada: "
    f"{TABELA_INVENTARIO}"
)

display(
    df_inventario.orderBy("arquivo")
)

# COMMAND ----------

# Comparação das colunas normalizadas

todos_os_campos = sorted(
    set(
        campo
        for campos in colunas_por_arquivo.values()
        for campo in campos
    )
)

linhas_comparacao = []

for campo in todos_os_campos:
    arquivos_com_campo = [
        arquivo
        for arquivo, campos in colunas_por_arquivo.items()
        if campo in campos
    ]

    linhas_comparacao.append({
        "campo_normalizado": campo,
        "quantidade_arquivos": len(
            arquivos_com_campo
        ),
        "arquivos": ", ".join(
            sorted(arquivos_com_campo)
        ),
    })

df_comparacao = spark.createDataFrame(
    linhas_comparacao
)

print("Comparação de campos entre os arquivos:")

display(
    df_comparacao.orderBy("campo_normalizado")
)

# COMMAND ----------

# Schema canônico preliminar

campos_obrigatorios = [
    "NUMERO_DO_CONTRIBUINTE",
    "ANO_DO_EXERCICIO",
    "NUMERO_DA_NL",
    "DATA_DO_CADASTRAMENTO",
    "NUMERO_DO_CONDOMINIO",
    "CODLOG_DO_IMOVEL",
    "NOME_DE_LOGRADOURO_DO_IMOVEL",
    "NUMERO_DO_IMOVEL",
    "COMPLEMENTO_DO_IMOVEL",
    "BAIRRO_DO_IMOVEL",
    "REFERENCIA_DO_IMOVEL",
    "CEP_DO_IMOVEL",
    "FRACAO_IDEAL",
    "AREA_DO_TERRENO",
    "AREA_CONSTRUIDA",
    "AREA_OCUPADA",
    "VALOR_DO_M2_DO_TERRENO",
    "VALOR_DO_M2_DE_CONSTRUCAO",
    "ANO_DA_CONSTRUCAO_CORRIGIDO",
    "QUANTIDADE_DE_PAVIMENTOS",
    "TESTADA_PARA_CALCULO",
    "TIPO_DE_USO_DO_IMOVEL",
    "TIPO_DE_PADRAO_DA_CONSTRUCAO",
    "TIPO_DE_TERRENO",
    "FATOR_DE_OBSOLESCENCIA",
    "FASE_DO_CONTRIBUINTE",
]

campos_presentes = {
    linha["campo_normalizado"]
    for linha in linhas_comparacao
}

campos_ausentes = sorted(
    set(campos_obrigatorios)
    - campos_presentes
)

print("Campos obrigatórios encontrados:")

for campo in campos_obrigatorios:
    status = (
        "OK"
        if campo in campos_presentes
        else "AUSENTE"
    )

    print(f"- {campo}: {status}")

if campos_ausentes:
    raise ValueError(
        "Existem campos obrigatórios ausentes: "
        f"{campos_ausentes}"
    )

# COMMAND ----------

print("=" * 80)
print("Inventário de schemas do IPTU concluído")
print("=" * 80)

print(
    f"Arquivos analisados: "
    f"{len(arquivos_iptu)}"
)

print(
    f"Campos canônicos identificados: "
    f"{len(todos_os_campos)}"
)

print(
    f"Tabela criada: "
    f"{TABELA_INVENTARIO}"
)

print(
    "O próximo passo será a ingestão dos arquivos "
    "na camada Bronze do IPTU."
)