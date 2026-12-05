# Databricks notebook source
# MAGIC %md
# MAGIC # 09 — Diagnóstico de cobertura geográfica do ITBI
# MAGIC
# MAGIC Este notebook investiga os registros sem bairro na fato Gold.
# MAGIC
# MAGIC Objetivos:
# MAGIC - medir a ausência de bairro por ano;
# MAGIC - verificar se o problema está concentrado em terrenos;
# MAGIC - analisar situação do SQL;
# MAGIC - avaliar endereço e uso do IPTU;
# MAGIC - identificar arquivos e abas com maior concentração;
# MAGIC - criar uma tabela de diagnóstico para auditoria.

# COMMAND ----------

from pyspark.sql import functions as F

TABELA_FATO = "workspace.gold.fato_itbi_transacoes"
TABELA_DIAGNOSTICO = (
    "workspace.gold.diagnostico_cobertura_itbi"
)

print(f"Fonte: {TABELA_FATO}")
print(f"Destino: {TABELA_DIAGNOSTICO}")

# COMMAND ----------

df_fato = spark.table(TABELA_FATO)

total_fato = df_fato.count()

print(f"Total de registros na fato: {total_fato:,}")

if total_fato == 0:
    raise ValueError("A tabela fato está vazia.")

# COMMAND ----------

df_diagnostico = (
    df_fato
    .withColumn(
        "flag_bairro_preenchido",
        F.col("bairro").isNotNull()
        & (F.trim(F.col("bairro")) != ""),
    )
    .withColumn(
        "flag_logradouro_preenchido",
        F.col("nome_logradouro").isNotNull()
        & (
            F.trim(F.col("nome_logradouro"))
            != ""
        ),
    )
    .withColumn(
        "flag_complemento_preenchido",
        F.col("complemento").isNotNull()
        & (
            F.trim(F.col("complemento"))
            != ""
        ),
    )
    .withColumn(
        "flag_uso_preenchido",
        F.col("uso_iptu").isNotNull()
        | F.col("descricao_uso_iptu").isNotNull(),
    )
    .withColumn(
        "categoria_situacao_sql",
        F.when(
            F.upper(
                F.coalesce(
                    F.col("situacao_sql"),
                    F.lit(""),
                )
            ).contains("PREDIAL"),
            F.lit("PREDIAL"),
        )
        .when(
            F.upper(
                F.coalesce(
                    F.col("situacao_sql"),
                    F.lit(""),
                )
            ).contains("TERRITORIAL"),
            F.lit("TERRITORIAL"),
        )
        .otherwise(F.lit("NAO_IDENTIFICADA")),
    )
    .withColumn(
        "categoria_bairro",
        F.when(
            F.col("flag_bairro_preenchido"),
            F.lit("BAIRRO_PREENCHIDO"),
        ).otherwise(
            F.lit("BAIRRO_AUSENTE")
        ),
    )
)

# COMMAND ----------

quantidade_bairro_ausente = (
    df_diagnostico
    .filter(~F.col("flag_bairro_preenchido"))
    .count()
)

quantidade_bairro_preenchido = (
    df_diagnostico
    .filter(F.col("flag_bairro_preenchido"))
    .count()
)

print(
    "Bairro preenchido: "
    f"{quantidade_bairro_preenchido:,}"
)
print(
    "Bairro ausente: "
    f"{quantidade_bairro_ausente:,}"
)

print(
    "Percentual sem bairro: "
    f"{quantidade_bairro_ausente / total_fato * 100:.2f}%"
)

# COMMAND ----------

print("Cobertura de bairro por ano:")

display(
    df_diagnostico
    .groupBy("ano_transacao")
    .agg(
        F.count("*").alias(
            "quantidade_registros"
        ),
        F.sum(
            F.when(
                F.col(
                    "flag_bairro_preenchido"
                ),
                1,
            ).otherwise(0)
        ).alias(
            "com_bairro"
        ),
        F.sum(
            F.when(
                ~F.col(
                    "flag_bairro_preenchido"
                ),
                1,
            ).otherwise(0)
        ).alias(
            "sem_bairro"
        ),
        F.round(
            F.avg(
                F.when(
                    F.col(
                        "flag_bairro_preenchido"
                    ),
                    1,
                ).otherwise(0)
            )
            * 100,
            2,
        ).alias(
            "percentual_com_bairro"
        ),
    )
    .orderBy("ano_transacao")
)

# COMMAND ----------

print("Bairro ausente por situação cadastral:")

display(
    df_diagnostico
    .groupBy(
        "categoria_situacao_sql",
        "categoria_bairro",
    )
    .agg(
        F.count("*").alias(
            "quantidade_registros"
        ),
        F.round(
            F.count("*") / total_fato * 100,
            2,
        ).alias(
            "percentual_base"
        ),
    )
    .orderBy(
        "categoria_situacao_sql",
        "categoria_bairro",
    )
)

# COMMAND ----------

print("Bairro ausente por uso do IPTU:")

display(
    df_diagnostico
    .groupBy(
        "categoria_bairro",
        "flag_uso_preenchido",
    )
    .agg(
        F.count("*").alias(
            "quantidade_registros"
        )
    )
    .orderBy(
        "categoria_bairro",
        "flag_uso_preenchido",
    )
)

# COMMAND ----------

print("Bairro ausente por natureza da transação:")

display(
    df_diagnostico
    .filter(~F.col("flag_bairro_preenchido"))
    .groupBy(
        "natureza_transacao_codigo",
        "natureza_transacao_descricao",
    )
    .agg(
        F.count("*").alias(
            "quantidade_registros"
        ),
        F.sum(
            "valor_transacao_declarado"
        ).alias(
            "valor_total_transacoes"
        ),
    )
    .orderBy(
        F.desc("quantidade_registros")
    )
    .limit(30)
)

# COMMAND ----------

print("Bairro ausente por arquivo:")

display(
    df_diagnostico
    .filter(~F.col("flag_bairro_preenchido"))
    .groupBy("arquivo_origem")
    .agg(
        F.count("*").alias(
            "quantidade_sem_bairro"
        ),
        F.countDistinct(
            "numero_cadastro_sql"
        ).alias(
            "sqls_distintos"
        ),
        F.sum(
            "valor_transacao_declarado"
        ).alias(
            "valor_total_transacoes"
        ),
    )
    .orderBy(
        F.desc("quantidade_sem_bairro")
    )
)

# COMMAND ----------

print("Bairro ausente por aba:")

display(
    df_diagnostico
    .filter(~F.col("flag_bairro_preenchido"))
    .groupBy(
        "arquivo_origem",
        "aba_origem",
    )
    .agg(
        F.count("*").alias(
            "quantidade_sem_bairro"
        ),
        F.countDistinct(
            "numero_cadastro_sql"
        ).alias(
            "sqls_distintos"
        ),
    )
    .orderBy(
        F.desc("quantidade_sem_bairro")
    )
    .limit(50)
)

# COMMAND ----------

print("Completude de endereço entre registros sem bairro:")

display(
    df_diagnostico
    .filter(~F.col("flag_bairro_preenchido"))
    .groupBy(
        "flag_logradouro_preenchido",
        "flag_complemento_preenchido",
    )
    .agg(
        F.count("*").alias(
            "quantidade_registros"
        ),
        F.round(
            F.count("*") / quantidade_bairro_ausente
            * 100,
            2,
        ).alias(
            "percentual_dos_sem_bairro"
        ),
    )
    .orderBy(
        F.desc("quantidade_registros")
    )
)

# COMMAND ----------

print("Distribuição dos registros sem bairro por uso:")

display(
    df_diagnostico
    .filter(~F.col("flag_bairro_preenchido"))
    .groupBy(
        "uso_iptu",
        "descricao_uso_iptu",
    )
    .agg(
        F.count("*").alias(
            "quantidade_registros"
        )
    )
    .orderBy(
        F.desc("quantidade_registros")
    )
    .limit(30)
)

# COMMAND ----------

(
    df_diagnostico
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_DIAGNOSTICO)
)

print(f"Tabela criada: {TABELA_DIAGNOSTICO}")

# COMMAND ----------

df_diagnostico_delta = spark.table(
    TABELA_DIAGNOSTICO
)

total_diagnostico = df_diagnostico_delta.count()

print(f"Total na fato: {total_fato:,}")
print(f"Total no diagnóstico: {total_diagnostico:,}")

if total_diagnostico != total_fato:
    raise ValueError(
        "A tabela de diagnóstico não reconciliou "
        "com a fato Gold."
    )

print("Diagnóstico reconciliado com a fato.")

# COMMAND ----------

print("Diagnóstico de cobertura concluído.")
print(f"Tabela criada: {TABELA_DIAGNOSTICO}")