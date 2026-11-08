# Databricks notebook source
# MAGIC %pip install openpyxl

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 — Inventário de schemas dos arquivos de ITBI
# MAGIC
# MAGIC Este notebook compara os arquivos de ITBI de 2019 a 2025.
# MAGIC
# MAGIC O objetivo é identificar:
# MAGIC - arquivos e abas disponíveis;
# MAGIC - quantidade de abas mensais;
# MAGIC - quantidade de colunas;
# MAGIC - presença ou ausência de cabeçalho;
# MAGIC - diferenças entre os cabeçalhos;
# MAGIC - abas auxiliares existentes em cada arquivo.
# MAGIC
# MAGIC Nenhum dado será alterado ou gravado nesta etapa.

# COMMAND ----------

import re
from itertools import zip_longest

import pandas as pd
from openpyxl import load_workbook

ITBI_VOLUME = "/Volumes/workspace/bronze/itbi_files"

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

print(f"Volume analisado: {ITBI_VOLUME}")

# COMMAND ----------

COLUNAS_CANONICAS = [
    "N° do Cadastro (SQL)",
    "Nome do Logradouro",
    "Número",
    "Complemento",
    "Bairro",
    "Referência",
    "CEP",
    "Natureza de Transação",
    "Valor de Transação (declarado pelo contribuinte)",
    "Data de Transação",
    "Valor Venal de Referência",
    "Proporção Transmitida (%)",
    "Valor Venal de Referência (proporcional)",
    "Base de Cálculo adotada",
    "Tipo de Financiamento",
    "Valor Financiado",
    "Cartório de Registro",
    "Matrícula do Imóvel",
    "Situação do SQL",
    "Área do Terreno (m2)",
    "Testada (m)",
    "Fração Ideal",
    "Área Construída (m2)",
    "Uso (IPTU)",
    "Descrição do uso (IPTU)",
    "Padrão (IPTU)",
    "Descrição do padrão (IPTU)",
    "ACC (IPTU)",
]

print(f"Quantidade esperada de colunas: {len(COLUNAS_CANONICAS)}")

# COMMAND ----------

def extrair_ano(nome_arquivo):
    resultado = re.search(r"(20\d{2})", nome_arquivo)

    if resultado:
        return int(resultado.group(1))

    return None


def aba_mensal(nome_aba):
    return bool(PADRAO_ABA_MENSAL.match(nome_aba.strip()))


def obter_primeira_linha(worksheet):
    return tuple(
        next(
            worksheet.iter_rows(
                min_row=1,
                max_row=1,
                values_only=True,
            ),
            tuple(),
        )
    )


def possui_cabecalho(primeira_linha):
    if not primeira_linha:
        return False

    primeiro_valor = primeira_linha[0]

    if not isinstance(primeiro_valor, str):
        return False

    primeiro_valor_normalizado = primeiro_valor.strip().lower()

    return (
        "cadastro" in primeiro_valor_normalizado
        and "sql" in primeiro_valor_normalizado
    )


def classificar_cabecalho(primeira_linha):
    if not possui_cabecalho(primeira_linha):
        return "SEM_CABECALHO"

    if len(primeira_linha) != len(COLUNAS_CANONICAS):
        return "QUANTIDADE_COLUNAS_DIVERGENTE"

    if list(primeira_linha) == COLUNAS_CANONICAS:
        return "PADRAO"

    return "NOMES_DIVERGENTES"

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

print(f"Quantidade de arquivos Excel encontrados: {len(arquivos_excel)}")

for arquivo in arquivos_excel:
    print(f"- {arquivo.name}")

if not arquivos_excel:
    raise FileNotFoundError(
        f"Nenhum arquivo Excel foi encontrado em {ITBI_VOLUME}."
    )

# COMMAND ----------

inventario_arquivos = []
inventario_abas = []
divergencias_cabecalhos = []

for arquivo in arquivos_excel:
    caminho_arquivo = arquivo.path.replace("dbfs:", "", 1)
    ano = extrair_ano(arquivo.name)

    print(f"\nAnalisando: {arquivo.name}")

    try:
        workbook = load_workbook(
            filename=caminho_arquivo,
            read_only=True,
            data_only=True,
        )

        nomes_abas_mensais = [
            nome_aba
            for nome_aba in workbook.sheetnames
            if aba_mensal(nome_aba)
        ]

        nomes_abas_auxiliares = [
            nome_aba
            for nome_aba in workbook.sheetnames
            if not aba_mensal(nome_aba)
        ]

        inventario_arquivos.append(
            {
                "arquivo": arquivo.name,
                "ano": ano,
                "status_leitura": "SUCESSO",
                "total_abas": len(workbook.sheetnames),
                "abas_mensais": len(nomes_abas_mensais),
                "abas_auxiliares": len(nomes_abas_auxiliares),
            }
        )

        for nome_aba in workbook.sheetnames:
            worksheet = workbook[nome_aba]
            primeira_linha = obter_primeira_linha(worksheet)
            mensal = aba_mensal(nome_aba)

            status_cabecalho = (
                classificar_cabecalho(primeira_linha)
                if mensal
                else "NAO_SE_APLICA"
            )

            inventario_abas.append(
                {
                    "arquivo": arquivo.name,
                    "ano": ano,
                    "aba": nome_aba,
                    "tipo_aba": "MENSAL" if mensal else "AUXILIAR",
                    "quantidade_colunas": len(primeira_linha),
                    "possui_cabecalho": (
                        possui_cabecalho(primeira_linha)
                        if mensal
                        else None
                    ),
                    "status_cabecalho": status_cabecalho,
                }
            )

            if mensal and possui_cabecalho(primeira_linha):
                for posicao, (esperado, encontrado) in enumerate(
                    zip_longest(
                        COLUNAS_CANONICAS,
                        primeira_linha,
                        fillvalue=None,
                    ),
                    start=1,
                ):
                    if esperado != encontrado:
                        divergencias_cabecalhos.append(
                            {
                                "arquivo": arquivo.name,
                                "ano": ano,
                                "aba": nome_aba,
                                "posicao": posicao,
                                "esperado": esperado,
                                "encontrado": encontrado,
                            }
                        )

        workbook.close()

        print(
            f"Concluído: {len(nomes_abas_mensais)} abas mensais "
            f"e {len(nomes_abas_auxiliares)} auxiliares."
        )

    except Exception as erro:
        inventario_arquivos.append(
            {
                "arquivo": arquivo.name,
                "ano": ano,
                "status_leitura": f"ERRO: {erro}",
                "total_abas": None,
                "abas_mensais": None,
                "abas_auxiliares": None,
            }
        )

        print(f"Erro ao analisar {arquivo.name}: {erro}")

# COMMAND ----------

df_arquivos = pd.DataFrame(inventario_arquivos).sort_values(
    by=["ano", "arquivo"],
    na_position="last",
)

print("Resumo dos arquivos:")
display(df_arquivos)

# COMMAND ----------

df_abas = pd.DataFrame(inventario_abas)

if not df_abas.empty:
    df_abas_mensais = (
        df_abas[df_abas["tipo_aba"] == "MENSAL"]
        .sort_values(by=["ano", "arquivo", "aba"])
        .reset_index(drop=True)
    )

    print("Inventário das abas mensais:")
    display(df_abas_mensais)
else:
    df_abas_mensais = pd.DataFrame()

    print("Nenhuma aba foi inventariada.")

# COMMAND ----------

if not df_abas_mensais.empty:
    resumo_schemas = (
        df_abas_mensais.groupby(
            ["ano", "arquivo"],
            dropna=False,
        )
        .agg(
            quantidade_abas=("aba", "count"),
            minimo_colunas=("quantidade_colunas", "min"),
            maximo_colunas=("quantidade_colunas", "max"),
            abas_com_cabecalho=("possui_cabecalho", "sum"),
            abas_sem_cabecalho=(
                "possui_cabecalho",
                lambda valores: (~valores.astype(bool)).sum(),
            ),
            cabecalhos_padrao=(
                "status_cabecalho",
                lambda valores: (valores == "PADRAO").sum(),
            ),
            cabecalhos_divergentes=(
                "status_cabecalho",
                lambda valores: valores.isin(
                    [
                        "NOMES_DIVERGENTES",
                        "QUANTIDADE_COLUNAS_DIVERGENTE",
                    ]
                ).sum(),
            ),
        )
        .reset_index()
        .sort_values(by=["ano", "arquivo"])
    )

    print("Resumo dos schemas por arquivo:")
    display(resumo_schemas)

# COMMAND ----------

df_divergencias = pd.DataFrame(divergencias_cabecalhos)

if not df_divergencias.empty:
    df_divergencias = df_divergencias.sort_values(
        by=["ano", "arquivo", "aba", "posicao"]
    ).reset_index(drop=True)

    print("Diferenças encontradas nos cabeçalhos:")
    display(df_divergencias)
else:
    print("Nenhuma diferença de nome foi encontrada nos cabeçalhos.")

# COMMAND ----------

if not df_abas.empty:
    df_abas_auxiliares = (
        df_abas[df_abas["tipo_aba"] == "AUXILIAR"]
        .sort_values(by=["ano", "arquivo", "aba"])
        .reset_index(drop=True)
    )

    print("Abas auxiliares encontradas:")
    display(df_abas_auxiliares)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validação das colunas além do schema canônico
# MAGIC
# MAGIC Esta etapa verifica se as colunas posteriores à posição 28
# MAGIC possuem algum valor ou se são apenas formatação residual do Excel.

# COMMAND ----------

validacao_colunas_extras = []

for arquivo in arquivos_excel:
    caminho_arquivo = arquivo.path.replace("dbfs:", "", 1)
    ano = extrair_ano(arquivo.name)

    workbook = load_workbook(
        filename=caminho_arquivo,
        read_only=True,
        data_only=True,
    )

    for nome_aba in workbook.sheetnames:
        if not aba_mensal(nome_aba):
            continue

        worksheet = workbook[nome_aba]
        primeira_linha = obter_primeira_linha(worksheet)
        quantidade_colunas = len(primeira_linha)

        if quantidade_colunas <= len(COLUNAS_CANONICAS):
            continue

        for posicao in range(
            len(COLUNAS_CANONICAS) + 1,
            quantidade_colunas + 1,
        ):
            valores_nao_vazios = []
            quantidade_nao_vazios = 0

            for linha in worksheet.iter_rows(
                min_col=posicao,
                max_col=posicao,
                values_only=True,
            ):
                valor = linha[0]

                if valor is not None and str(valor).strip() != "":
                    quantidade_nao_vazios += 1

                    if len(valores_nao_vazios) < 5:
                        valores_nao_vazios.append(valor)

            validacao_colunas_extras.append(
                {
                    "arquivo": arquivo.name,
                    "ano": ano,
                    "aba": nome_aba,
                    "posicao_coluna": posicao,
                    "quantidade_valores_nao_vazios": quantidade_nao_vazios,
                    "exemplos": str(valores_nao_vazios),
                }
            )

    workbook.close()

df_colunas_extras = pd.DataFrame(validacao_colunas_extras)

print("Validação das colunas extras:")
display(df_colunas_extras)

# COMMAND ----------

print("Inventário de schemas concluído com sucesso.")
print(
    "Use os resultados para definir as regras de leitura "
    "e o schema canônico da camada Bronze."
)