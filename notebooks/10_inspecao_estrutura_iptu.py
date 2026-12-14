# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 10 — Inspeção da estrutura dos arquivos IPTU
# MAGIC
# MAGIC Este notebook identifica os arquivos CSV do IPTU,
# MAGIC seus delimitadores, dimensões, colunas e amostras iniciais.

# COMMAND ----------

import csv

# COMMAND ----------

IPTU_VOLUME = "/Volumes/workspace/bronze/iptu_files"

print(f"Volume do IPTU: {IPTU_VOLUME}")

arquivos_volume = dbutils.fs.ls(IPTU_VOLUME)

arquivos_iptu = [
    arquivo
    for arquivo in arquivos_volume
    if not arquivo.isDir()
    and arquivo.name.lower().endswith(".csv")
]

if not arquivos_iptu:
    raise FileNotFoundError(
        "Nenhum arquivo CSV foi encontrado "
        "no volume do IPTU."
    )

print("Arquivos CSV encontrados:")

for arquivo in sorted(
    arquivos_iptu,
    key=lambda item: item.name
):
    print(
        f"- {arquivo.name} | "
        f"{arquivo.size:,} bytes"
    )

# COMMAND ----------

# Verificação dos anos esperados

anos_esperados = list(range(2019, 2026))

anos_encontrados = []

for arquivo in arquivos_iptu:
    nome = arquivo.name.upper()

    for ano in anos_esperados:
        if str(ano) in nome:
            anos_encontrados.append(ano)

anos_encontrados = sorted(set(anos_encontrados))
anos_ausentes = sorted(
    set(anos_esperados) - set(anos_encontrados)
)

print(f"Anos encontrados: {anos_encontrados}")

if anos_ausentes:
    print(
        f"Atenção: arquivos ausentes para os anos: "
        f"{anos_ausentes}"
    )
else:
    print(
        "Todos os anos de 2019 a 2025 "
        "foram encontrados."
    )

# COMMAND ----------

def caminho_local(caminho):
    if caminho.startswith("dbfs:"):
        return caminho.replace("dbfs:", "", 1)

    return caminho


def caminho_arquivo(arquivo):
    return caminho_local(arquivo.path)


def detectar_delimitador(caminho):
    with open(
        caminho,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as arquivo:
        amostra = arquivo.read(10000)

    candidatos = [";", ",", "|", "\t"]

    try:
        resultado = csv.Sniffer().sniff(
            amostra,
            delimiters="".join(candidatos)
        )

        return resultado.delimiter

    except Exception:
        return ";"


# COMMAND ----------

inventario_csv = []

for arquivo in sorted(
    arquivos_iptu,
    key=lambda item: item.name
):
    caminho = caminho_arquivo(arquivo)

    print("\n" + "=" * 80)
    print(f"Arquivo: {arquivo.name}")
    print("=" * 80)

    delimitador = detectar_delimitador(caminho)

    print(
        f"Delimitador identificado: "
        f"{repr(delimitador)}"
    )

    try:
        df_csv = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "false")
            .option("sep", delimitador)
            .option("encoding", "UTF-8")
            .option("quote", '"')
            .option("escape", '"')
            .csv(caminho)
        )

        quantidade_linhas = df_csv.count()
        quantidade_colunas = len(df_csv.columns)

        print(
            f"Quantidade de linhas: "
            f"{quantidade_linhas:,}"
        )

        print(
            f"Quantidade de colunas: "
            f"{quantidade_colunas}"
        )

        print("Colunas encontradas:")

        for numero, coluna in enumerate(
            df_csv.columns,
            start=1
        ):
            print(f"{numero}. {coluna}")

        print("Amostra das primeiras 5 linhas:")

        display(df_csv.limit(5))

        inventario_csv.append({
            "arquivo": arquivo.name,
            "delimitador": delimitador,
            "linhas": quantidade_linhas,
            "colunas": quantidade_colunas,
            "nomes_colunas": str(df_csv.columns),
        })

    except Exception as erro:
        print(
            f"Erro ao ler o arquivo "
            f"{arquivo.name}: {erro}"
        )

# COMMAND ----------

# Inventário consolidado

if inventario_csv:
    df_inventario = spark.createDataFrame(
        inventario_csv
    )

    print("Inventário consolidado dos arquivos:")

    display(
        df_inventario.orderBy("arquivo")
    )

# COMMAND ----------

# Verificação preliminar de colunas relacionadas ao modelo

palavras_chave = [
    "sql",
    "setor",
    "quadra",
    "lote",
    "logradouro",
    "endereco",
    "endereço",
    "bairro",
    "area",
    "área",
    "constru",
    "valor",
    "uso",
    "padrao",
    "padrão"
]

print(
    "Colunas potencialmente úteis "
    "para a integração com o ITBI:"
)

colunas_identificadas = set()

for item in inventario_csv:
    nomes = item["nomes_colunas"]

    for coluna in nomes.split("'"):
        coluna_normalizada = coluna.lower()

        if any(
            palavra in coluna_normalizada
            for palavra in palavras_chave
        ):
            colunas_identificadas.add(coluna)

for coluna in sorted(colunas_identificadas):
    print(f"- {coluna}")

# COMMAND ----------

print("=" * 80)
print("Resumo da inspeção do IPTU")
print("=" * 80)

print(
    f"Arquivos CSV encontrados: "
    f"{len(arquivos_iptu)}"
)

print(
    f"Arquivos processados com sucesso: "
    f"{len(inventario_csv)}"
)

print(
    f"Anos encontrados: "
    f"{anos_encontrados}"
)

if anos_ausentes:
    print(
        f"Anos ausentes: "
        f"{anos_ausentes}"
    )

print(
    "Inspeção da estrutura do IPTU "
    "concluída."
)

print(
    "Use os resultados para definir o "
    "schema canônico da camada Bronze."
)