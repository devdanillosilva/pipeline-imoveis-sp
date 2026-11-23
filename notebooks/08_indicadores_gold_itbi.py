# Databricks notebook source
# MAGIC %md
# MAGIC # 08 — Indicadores analíticos Gold do ITBI
# MAGIC
# MAGIC Este notebook cria indicadores:
# MAGIC
# MAGIC - mensais;
# MAGIC - por bairro e ano;
# MAGIC - por uso do imóvel e ano;
# MAGIC - por tipo de financiamento;
# MAGIC - Minha Casa Minha Vida;
# MAGIC - valor mediano;
# MAGIC - preço mediano por metro quadrado.
# MAGIC
# MAGIC O período analítico principal será de 2019 a 2025.

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import functions as F

TABELA_FATO = "workspace.gold.fato_itbi_transacoes"

TABELA_MENSAL = (
    "workspace.gold.indicadores_itbi_mensais"
)

TABELA_BAIRRO = (
    "workspace.gold.indicadores_itbi_bairro_ano"
)

TABELA_USO = (
    "workspace.gold.indicadores_itbi_uso_ano"
)

TABELA_FINANCIAMENTO = (
    "workspace.gold.indicadores_itbi_financiamento_ano"
)

ANO_INICIAL = 2019
ANO_FINAL = 2025

DATA_HORA_ATUALIZACAO_UTC = datetime.now(
    timezone.utc
).replace(tzinfo=None)

print(f"Fato de origem: {TABELA_FATO}")
print(
    f"Período principal: "
    f"{ANO_INICIAL} a {ANO_FINAL}"
)

# COMMAND ----------

df_fato = spark.table(TABELA_FATO)

total_fato = df_fato.count()

print(f"Total da fato: {total_fato:,}")

if total_fato == 0:
    raise ValueError("A tabela fato está vazia.")

# COMMAND ----------

df_periodo = (
    df_fato
    .filter(
        F.col("ano_transacao").between(
            ANO_INICIAL,
            ANO_FINAL,
        )
    )
)

total_periodo = df_periodo.count()

print(
    "Registros no período principal: "
    f"{total_periodo:,}"
)
print(
    "Registros fora do período principal: "
    f"{total_fato - total_periodo:,}"
)

# COMMAND ----------

df_analitico = (
    df_periodo

    # Compra e venda
    .withColumn(
        "_flag_compra_venda",
        F.col("natureza_transacao_codigo") == 1,
    )

    # Financiamento
    .withColumn(
        "_flag_financiada",
        F.col("valor_financiado").isNotNull()
        & (F.col("valor_financiado") > 0),
    )

    # Minha Casa Minha Vida
    .withColumn(
        "_flag_mcmv",
        (
            F.col("tipo_financiamento_codigo") == 2
        )
        | (
            F.upper(
                F.coalesce(
                    F.col(
                        "tipo_financiamento_descricao"
                    ),
                    F.lit(""),
                )
            ).contains("MINHA CASA")
        ),
    )

    # Imóveis residenciais
    .withColumn(
        "_flag_residencial",
        F.upper(
            F.coalesce(
                F.col("descricao_uso_iptu"),
                F.lit(""),
            )
        ).contains("RESID")
        | F.upper(
            F.coalesce(
                F.col("descricao_padrao_iptu"),
                F.lit(""),
            )
        ).contains("RESIDENCIAL"),
    )

    # Valor válido de compra e venda
    .withColumn(
        "_valor_compra_venda",
        F.when(
            F.col("_flag_compra_venda")
            & F.col(
                "valor_transacao_declarado"
            ).isNotNull()
            & (
                F.col(
                    "valor_transacao_declarado"
                ) > 0
            ),
            F.col(
                "valor_transacao_declarado"
            ),
        ),
    )

    # Valor por metro quadrado
    .withColumn(
        "_valor_m2",
        F.when(
            F.col("_flag_compra_venda")
            & F.col(
                "valor_transacao_declarado"
            ).isNotNull()
            & (
                F.col(
                    "valor_transacao_declarado"
                ) > 0
            )
            & F.col(
                "area_construida_m2"
            ).isNotNull()
            & (
                F.col("area_construida_m2") > 0
            ),
            (
                F.col(
                    "valor_transacao_declarado"
                )
                / F.col("area_construida_m2")
            ).cast("decimal(20,2)"),
        ),
    )

    .withColumn(
        "_area_construida_compra_venda",
        F.when(
            F.col("_flag_compra_venda")
            & F.col(
                "area_construida_m2"
            ).isNotNull()
            & (
                F.col("area_construida_m2") > 0
            ),
            F.col("area_construida_m2"),
        ),
    )

    # Categoria de financiamento
    .withColumn(
        "_categoria_financiamento",
        F.when(
            F.col("_flag_mcmv"),
            F.lit("MINHA CASA MINHA VIDA"),
        )
        .when(
            F.col("_flag_financiada")
            & F.col(
                "tipo_financiamento_descricao"
            ).isNotNull(),
            F.col(
                "tipo_financiamento_descricao"
            ),
        )
        .when(
            F.col("_flag_financiada"),
            F.lit(
                "FINANCIAMENTO NAO INFORMADO"
            ),
        )
        .otherwise(
            F.lit("SEM FINANCIAMENTO"),
        ),
    )
)

# COMMAND ----------

def metricas_indicadores():
    return [
        F.count("*").alias(
            "quantidade_transacoes"
        ),

        F.sum(
            F.when(
                F.col("_flag_compra_venda"),
                1,
            ).otherwise(0)
        ).alias(
            "quantidade_compra_venda"
        ),

        F.sum(
            F.when(
                F.col("_flag_financiada"),
                1,
            ).otherwise(0)
        ).alias(
            "quantidade_financiadas"
        ),

        F.sum(
            F.when(
                F.col("_flag_mcmv"),
                1,
            ).otherwise(0)
        ).alias(
            "quantidade_mcmv"
        ),

        F.sum(
            F.when(
                F.col("_flag_residencial"),
                1,
            ).otherwise(0)
        ).alias(
            "quantidade_residenciais"
        ),

        F.sum(
            "valor_transacao_declarado"
        ).alias(
            "valor_total_transacoes"
        ),

        F.sum(
            "_valor_compra_venda"
        ).alias(
            "valor_total_compra_venda"
        ),

        F.percentile_approx(
            "_valor_compra_venda",
            0.5,
            10000,
        ).alias(
            "valor_mediano_compra_venda"
        ),

        F.count(
            "_valor_m2"
        ).alias(
            "quantidade_com_valor_m2"
        ),

        F.avg(
            "_valor_m2"
        ).cast(
            "decimal(20,2)"
        ).alias(
            "valor_m2_medio"
        ),

        F.percentile_approx(
            "_valor_m2",
            0.25,
            10000,
        ).alias(
            "valor_m2_percentil_25"
        ),

        F.percentile_approx(
            "_valor_m2",
            0.5,
            10000,
        ).alias(
            "valor_m2_mediano"
        ),

        F.percentile_approx(
            "_valor_m2",
            0.75,
            10000,
        ).alias(
            "valor_m2_percentil_75"
        ),

        F.percentile_approx(
            "_area_construida_compra_venda",
            0.5,
            10000,
        ).alias(
            "area_construida_mediana_m2"
        ),
    ]


def adicionar_percentuais(df):
    return (
        df
        .withColumn(
            "percentual_compra_venda",
            F.round(
                F.col(
                    "quantidade_compra_venda"
                )
                / F.col(
                    "quantidade_transacoes"
                )
                * 100,
                4,
            ),
        )
        .withColumn(
            "percentual_financiadas",
            F.round(
                F.col(
                    "quantidade_financiadas"
                )
                / F.col(
                    "quantidade_transacoes"
                )
                * 100,
                4,
            ),
        )
        .withColumn(
            "percentual_mcmv",
            F.round(
                F.col("quantidade_mcmv")
                / F.col(
                    "quantidade_transacoes"
                )
                * 100,
                4,
            ),
        )
        .withColumn(
            "percentual_residenciais",
            F.round(
                F.col(
                    "quantidade_residenciais"
                )
                / F.col(
                    "quantidade_transacoes"
                )
                * 100,
                4,
            ),
        )
        .withColumn(
            "flag_amostra_valor_m2_suficiente",
            F.col(
                "quantidade_com_valor_m2"
            ) >= 30,
        )
        .withColumn(
            "data_hora_atualizacao_utc",
            F.lit(
                DATA_HORA_ATUALIZACAO_UTC
            ).cast("timestamp"),
        )
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Indicadores mensais

# COMMAND ----------

df_indicadores_mensais = (
    df_analitico
    .groupBy(
        "ano_transacao",
        "mes_transacao",
    )
    .agg(
        *metricas_indicadores()
    )
    .transform(
        adicionar_percentuais
    )
    .withColumn(
        "data_referencia_mes",
        F.make_date(
            F.col("ano_transacao"),
            F.col("mes_transacao"),
            F.lit(1),
        ),
    )
    .select(
        "data_referencia_mes",
        "ano_transacao",
        "mes_transacao",
        "quantidade_transacoes",
        "quantidade_compra_venda",
        "quantidade_financiadas",
        "quantidade_mcmv",
        "quantidade_residenciais",
        "valor_total_transacoes",
        "valor_total_compra_venda",
        "valor_mediano_compra_venda",
        "quantidade_com_valor_m2",
        "valor_m2_medio",
        "valor_m2_percentil_25",
        "valor_m2_mediano",
        "valor_m2_percentil_75",
        "area_construida_mediana_m2",
        "percentual_compra_venda",
        "percentual_financiadas",
        "percentual_mcmv",
        "percentual_residenciais",
        "flag_amostra_valor_m2_suficiente",
        "data_hora_atualizacao_utc",
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Indicadores por bairro e ano

# COMMAND ----------

df_indicadores_bairro = (
    df_analitico
    .filter(
        F.col("bairro").isNotNull()
        & (F.trim(F.col("bairro")) != "")
    )
    .groupBy(
        "ano_transacao",
        "bairro",
    )
    .agg(
        *metricas_indicadores()
    )
    .transform(
        adicionar_percentuais
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Indicadores por uso do imóvel e ano

# COMMAND ----------

df_indicadores_uso = (
    df_analitico
    .filter(
        F.col("uso_iptu").isNotNull()
        | F.col(
            "descricao_uso_iptu"
        ).isNotNull()
    )
    .groupBy(
        "ano_transacao",
        "uso_iptu",
        "descricao_uso_iptu",
    )
    .agg(
        *metricas_indicadores()
    )
    .transform(
        adicionar_percentuais
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Indicadores de financiamento por ano

# COMMAND ----------

df_indicadores_financiamento = (
    df_analitico
    .groupBy(
        "ano_transacao",
        "_categoria_financiamento",
    )
    .agg(
        *metricas_indicadores()
    )
    .transform(
        adicionar_percentuais
    )
    .withColumnRenamed(
        "_categoria_financiamento",
        "categoria_financiamento",
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação das tabelas Gold

# COMMAND ----------

def gravar_tabela(df, nome_tabela):
    (
        df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(nome_tabela)
    )

    print(f"Tabela criada: {nome_tabela}")


gravar_tabela(
    df_indicadores_mensais,
    TABELA_MENSAL,
)

gravar_tabela(
    df_indicadores_bairro,
    TABELA_BAIRRO,
)

gravar_tabela(
    df_indicadores_uso,
    TABELA_USO,
)

gravar_tabela(
    df_indicadores_financiamento,
    TABELA_FINANCIAMENTO,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validações

# COMMAND ----------

df_mensal_delta = spark.table(TABELA_MENSAL)
df_bairro_delta = spark.table(TABELA_BAIRRO)
df_uso_delta = spark.table(TABELA_USO)
df_financiamento_delta = spark.table(
    TABELA_FINANCIAMENTO
)

total_reconciliado_mensal = (
    df_mensal_delta
    .agg(
        F.sum(
            "quantidade_transacoes"
        ).alias("total")
    )
    .first()["total"]
)

print(
    "Total no período principal: "
    f"{total_periodo:,}"
)
print(
    "Total reconciliado nos indicadores mensais: "
    f"{total_reconciliado_mensal:,}"
)

if total_reconciliado_mensal != total_periodo:
    raise ValueError(
        "Os indicadores mensais não reconciliaram "
        "com a fato."
    )

print("Indicadores mensais reconciliados.")

# COMMAND ----------

total_reconciliado_financiamento = (
    df_financiamento_delta
    .agg(
        F.sum(
            "quantidade_transacoes"
        ).alias("total")
    )
    .first()["total"]
)

print(
    "Total reconciliado no financiamento: "
    f"{total_reconciliado_financiamento:,}"
)

if (
    total_reconciliado_financiamento
    != total_periodo
):
    raise ValueError(
        "Os indicadores de financiamento "
        "não reconciliaram com a fato."
    )

print("Indicadores de financiamento reconciliados.")

# COMMAND ----------

total_bairro = (
    df_bairro_delta
    .agg(
        F.sum(
            "quantidade_transacoes"
        ).alias("total")
    )
    .first()["total"]
)

total_uso = (
    df_uso_delta
    .agg(
        F.sum(
            "quantidade_transacoes"
        ).alias("total")
    )
    .first()["total"]
)

print(
    "Registros representados por bairro: "
    f"{total_bairro:,}"
)
print(
    "Registros sem bairro nos indicadores: "
    f"{total_periodo - total_bairro:,}"
)
print(
    "Registros representados por uso: "
    f"{total_uso:,}"
)
print(
    "Registros sem uso nos indicadores: "
    f"{total_periodo - total_uso:,}"
)

# COMMAND ----------

print("Resumo anual dos indicadores:")

display(
    df_mensal_delta
    .groupBy("ano_transacao")
    .agg(
        F.sum(
            "quantidade_transacoes"
        ).alias(
            "quantidade_transacoes"
        ),
        F.sum(
            "quantidade_compra_venda"
        ).alias(
            "quantidade_compra_venda"
        ),
        F.sum(
            "quantidade_financiadas"
        ).alias(
            "quantidade_financiadas"
        ),
        F.sum(
            "quantidade_mcmv"
        ).alias(
            "quantidade_mcmv"
        ),
        F.sum(
            "valor_total_compra_venda"
        ).alias(
            "valor_total_compra_venda"
        ),
    )
    .orderBy("ano_transacao")
)

# COMMAND ----------

print("Indicadores mensais mais recentes:")

display(
    df_mensal_delta
    .orderBy(
        F.desc("data_referencia_mes")
    )
    .limit(24)
)

# COMMAND ----------

print(
    "Bairros com maior valor mediano por m² em 2025 "
    "e amostra mínima de 30 registros:"
)

display(
    df_bairro_delta
    .filter(
        (F.col("ano_transacao") == ANO_FINAL)
        & F.col(
            "flag_amostra_valor_m2_suficiente"
        )
    )
    .select(
        "bairro",
        "quantidade_transacoes",
        "quantidade_com_valor_m2",
        "valor_mediano_compra_venda",
        "valor_m2_mediano",
        "valor_m2_percentil_25",
        "valor_m2_percentil_75",
        "percentual_financiadas",
        "percentual_mcmv",
    )
    .orderBy(
        F.desc("valor_m2_mediano")
    )
    .limit(30)
)

# COMMAND ----------

print("Indicadores Gold concluídos.")
print(TABELA_MENSAL)
print(TABELA_BAIRRO)
print(TABELA_USO)
print(TABELA_FINANCIAMENTO)