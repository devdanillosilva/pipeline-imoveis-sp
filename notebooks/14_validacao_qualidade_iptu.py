# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 14 — Validação da qualidade do IPTU

# COMMAND ----------

from pyspark.sql import functions as F

TABELA_BRONZE = (
    "workspace.bronze.iptu_cadastro_raw"
)

TABELA_SILVER = (
    "workspace.silver.iptu_cadastro_tratado"
)

TABELA_VALIDACAO = (
    "workspace.silver.validacao_qualidade_iptu"
)

TABELA_EXCECOES = (
    "workspace.silver.iptu_excecoes_qualidade"
)

# COMMAND ----------

df_bronze = spark.table(TABELA_BRONZE)
df_silver = spark.table(TABELA_SILVER)

total_bronze = df_bronze.count()
total_silver = df_silver.count()

print(f"Total da Bronze: {total_bronze:,}")
print(f"Total da Silver: {total_silver:,}")

# COMMAND ----------

# Validação da quantidade de registros

if total_bronze != total_silver:
    raise ValueError(
        "A quantidade de registros da Silver "
        "não coincide com a Bronze."
    )

print(
    "Contagem entre Bronze e Silver "
    "validada com sucesso."
)

# COMMAND ----------

# Indicadores principais

sql_invalido = df_silver.filter(
    ~F.coalesce(
        F.col("sql_valido"),
        F.lit(False)
    )
).count()

sql_nulo = df_silver.filter(
    F.col("numero_do_contribuinte").isNull()
).count()

bairro_ausente = df_silver.filter(
    ~F.coalesce(
        F.col("bairro_preenchido"),
        F.lit(False)
    )
).count()

logradouro_ausente = df_silver.filter(
    ~F.coalesce(
        F.col("logradouro_preenchido"),
        F.lit(False)
    )
).count()

area_invalida = df_silver.filter(
    ~F.coalesce(
        F.col("area_construida_valida"),
        F.lit(False)
    )
).count()

valor_m2_invalido = df_silver.filter(
    ~F.coalesce(
        F.col("valor_m2_construcao_valido"),
        F.lit(False)
    )
).count()

data_ausente = df_silver.filter(
    F.col("data_do_cadastramento").isNull()
).count()

# COMMAND ----------

# Validação da existência dos anos esperados

anos_encontrados = [
    linha["ano_arquivo"]
    for linha in (
        df_silver
        .select("ano_arquivo")
        .distinct()
        .orderBy("ano_arquivo")
        .collect()
    )
]

anos_esperados = list(range(2019, 2026))
anos_ausentes = sorted(
    set(anos_esperados) - set(anos_encontrados)
)

print(f"Anos encontrados: {anos_encontrados}")

if anos_ausentes:
    print(f"Anos ausentes: {anos_ausentes}")
else:
    print(
        "Todos os anos de 2019 a 2025 "
        "estão presentes."
    )

# COMMAND ----------

# Verificação de duplicidade por imóvel e ano

df_chaves_duplicadas = (
    df_silver
    .filter(
        F.col("numero_do_contribuinte").isNotNull()
    )
    .groupBy(
        "numero_do_contribuinte",
        "ano_arquivo"
    )
    .count()
    .filter(F.col("count") > 1)
)

grupos_duplicados = df_chaves_duplicadas.count()

registros_duplicados = (
    df_chaves_duplicadas
    .agg(
        F.sum("count").alias(
            "total_registros_duplicados"
        )
    )
    .collect()[0]["total_registros_duplicados"]
)

if registros_duplicados is None:
    registros_duplicados = 0

print(
    f"Grupos duplicados por SQL e ano: "
    f"{grupos_duplicados:,}"
)

print(
    f"Registros envolvidos em duplicidades: "
    f"{int(registros_duplicados):,}"
)

# COMMAND ----------

# Criação do resumo de qualidade

def status_zero(valor):
    return "OK" if valor == 0 else "ATENÇÃO"


def status_anos(valor):
    return "OK" if valor == 0 else "ATENÇÃO"


resumo = [
    {
        "indicador": "total_bronze",
        "valor": int(total_bronze),
        "status": "OK",
    },
    {
        "indicador": "total_silver",
        "valor": int(total_silver),
        "status": "OK",
    },
    {
        "indicador": "sql_invalido",
        "valor": int(sql_invalido),
        "status": status_zero(sql_invalido),
    },
    {
        "indicador": "sql_nulo",
        "valor": int(sql_nulo),
        "status": status_zero(sql_nulo),
    },
    {
        "indicador": "bairro_ausente",
        "valor": int(bairro_ausente),
        "status": "INFORMATIVO",
    },
    {
        "indicador": "logradouro_ausente",
        "valor": int(logradouro_ausente),
        "status": "INFORMATIVO",
    },
    {
        "indicador": "area_construida_invalida",
        "valor": int(area_invalida),
        "status": status_zero(area_invalida),
    },
    {
        "indicador": "valor_m2_invalido",
        "valor": int(valor_m2_invalido),
        "status": status_zero(valor_m2_invalido),
    },
    {
        "indicador": "data_cadastramento_ausente",
        "valor": int(data_ausente),
        "status": "INFORMATIVO",
    },
    {
        "indicador": "anos_ausentes",
        "valor": len(anos_ausentes),
        "status": status_anos(
            len(anos_ausentes)
        ),
    },
    {
        "indicador": "grupos_duplicados",
        "valor": int(grupos_duplicados),
        "status": "INFORMATIVO",
    },
    {
        "indicador": "registros_duplicados",
        "valor": int(registros_duplicados),
        "status": "INFORMATIVO",
    },
]

df_resumo = spark.createDataFrame(resumo)

# COMMAND ----------

# Gravação da tabela de validação

(
    df_resumo.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_VALIDACAO)
)

display(
    df_resumo.orderBy("indicador")
)

# COMMAND ----------

# Registros enviados para auditoria de qualidade

df_excecoes = (
    df_silver
    .withColumn(
        "motivo_qualidade",
        F.concat_ws(
            "; ",
            F.when(
                ~F.coalesce(
                    F.col("sql_valido"),
                    F.lit(False)
                ),
                F.lit("SQL_INVALIDO")
            ),
            F.when(
                ~F.coalesce(
                    F.col("area_construida_valida"),
                    F.lit(False)
                ),
                F.lit("AREA_CONSTRUIDA_INVALIDA")
            ),
            F.when(
                ~F.coalesce(
                    F.col("valor_m2_construcao_valido"),
                    F.lit(False)
                ),
                F.lit("VALOR_M2_INVALIDO")
            ),
        )
    )
    .filter(
        F.col("motivo_qualidade") != ""
    )
)

(
    df_excecoes.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_EXCECOES)
)

total_excecoes = df_excecoes.count()

print(
    f"Registros enviados para auditoria: "
    f"{total_excecoes:,}"
)

# COMMAND ----------

# Distribuição por ano

df_por_ano = (
    df_silver
    .groupBy("ano_arquivo")
    .agg(
        F.count("*").alias("total_registros"),
        F.sum(
            F.when(
                F.col("bairro_preenchido"),
                1
            ).otherwise(0)
        ).alias("bairro_preenchido"),
        F.sum(
            F.when(
                ~F.col("bairro_preenchido"),
                1
            ).otherwise(0)
        ).alias("bairro_ausente"),
    )
    .orderBy("ano_arquivo")
)

display(df_por_ano)

# COMMAND ----------

print(
    "Validação de qualidade do IPTU "
    "concluída com sucesso."
)

print(
    f"Tabela de validação: "
    f"{TABELA_VALIDACAO}"
)

print(
    f"Tabela de exceções: "
    f"{TABELA_EXCECOES}"
)