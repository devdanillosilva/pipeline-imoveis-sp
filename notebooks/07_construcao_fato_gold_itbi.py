# Databricks notebook source
# MAGIC %md
# MAGIC # 07 — Construção da fato Gold do ITBI
# MAGIC
# MAGIC Este notebook:
# MAGIC
# MAGIC - lê os registros elegíveis da Silver;
# MAGIC - deduplica registros exatamente iguais pelo `hash_conteudo`;
# MAGIC - mantém a ocorrência mais antiga de cada hash;
# MAGIC - preserva os registros excedentes em uma tabela de auditoria;
# MAGIC - cria a tabela fato Gold;
# MAGIC - valida integralmente as contagens.

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import Window
from pyspark.sql import functions as F

VIEW_ELEGIVEIS_GOLD = (
    "workspace.silver.vw_itbi_transacoes_elegiveis_gold"
)

TABELA_FATO_GOLD = (
    "workspace.gold.fato_itbi_transacoes"
)

TABELA_DUPLICIDADES = (
    "workspace.silver.itbi_duplicidades_exatas"
)

VERSAO_REGRA_GOLD = "v1_deduplicacao_hash"

DATA_HORA_CARGA_GOLD_UTC = datetime.now(
    timezone.utc
).replace(tzinfo=None)

print(f"Origem: {VIEW_ELEGIVEIS_GOLD}")
print(f"Fato Gold: {TABELA_FATO_GOLD}")
print(f"Auditoria: {TABELA_DUPLICIDADES}")
print(f"Regra: {VERSAO_REGRA_GOLD}")

# COMMAND ----------

spark.sql(
    "CREATE SCHEMA IF NOT EXISTS workspace.gold"
)

df_origem = spark.table(VIEW_ELEGIVEIS_GOLD)

total_origem = df_origem.count()

print(
    "Registros elegíveis recebidos: "
    f"{total_origem:,}"
)

if total_origem == 0:
    raise ValueError(
        "A view elegível para Gold está vazia."
    )

# COMMAND ----------

hashes_nulos = (
    df_origem
    .filter(
        F.col("hash_conteudo").isNull()
    )
    .count()
)

print(f"Hashes nulos: {hashes_nulos:,}")

if hashes_nulos > 0:
    raise ValueError(
        "Existem registros sem hash de conteúdo."
    )

# COMMAND ----------

janela_ordem = (
    Window
    .partitionBy("hash_conteudo")
    .orderBy(
        F.col("ano_arquivo").asc_nulls_last(),
        F.col("mes_aba_numero").asc_nulls_last(),
        F.col(
            "numero_linha_origem"
        ).asc_nulls_last(),
        F.col("id_registro").asc(),
    )
)

janela_grupo = (
    Window
    .partitionBy("hash_conteudo")
)

janela_grupo_ordenada = (
    janela_ordem
    .rowsBetween(
        Window.unboundedPreceding,
        Window.unboundedFollowing,
    )
)

# COMMAND ----------

df_classificado = (
    df_origem
    .withColumn(
        "_quantidade_ocorrencias_hash",
        F.count("*").over(janela_grupo),
    )
    .withColumn(
        "_ordem_ocorrencia",
        F.row_number().over(janela_ordem),
    )
    .withColumn(
        "_id_registro_mantido",
        F.first(
            "id_registro",
            ignorenulls=True,
        ).over(janela_grupo_ordenada),
    )
)

# COMMAND ----------

df_fato_gold = (
    df_classificado
    .filter(
        F.col("_ordem_ocorrencia") == 1
    )
    .drop(
        "_ordem_ocorrencia",
        "_id_registro_mantido",
    )
    .withColumnRenamed(
        "_quantidade_ocorrencias_hash",
        "quantidade_ocorrencias_origem",
    )
    .withColumn(
        "flag_possui_duplicidade_origem",
        F.col(
            "quantidade_ocorrencias_origem"
        ) > 1,
    )
    .withColumn(
        "versao_regra_gold",
        F.lit(VERSAO_REGRA_GOLD),
    )
    .withColumn(
        "data_hora_carga_gold_utc",
        F.lit(
            DATA_HORA_CARGA_GOLD_UTC
        ).cast("timestamp"),
    )
)

# COMMAND ----------

df_duplicidades = (
    df_classificado
    .filter(
        F.col("_ordem_ocorrencia") > 1
    )
    .select(
        F.col("id_registro").alias(
            "id_registro_removido"
        ),
        F.col("_id_registro_mantido").alias(
            "id_registro_mantido"
        ),
        F.col("hash_conteudo"),
        F.col("_ordem_ocorrencia").alias(
            "ordem_ocorrencia"
        ),
        F.col(
            "_quantidade_ocorrencias_hash"
        ).alias(
            "quantidade_ocorrencias_hash"
        ),

        F.col("arquivo_origem"),
        F.col("aba_origem"),
        F.col("ano_arquivo"),
        F.col("mes_aba"),
        F.col("mes_aba_numero"),
        F.col("numero_linha_origem"),

        F.col("numero_cadastro_sql"),
        F.col("data_transacao"),
        F.col("valor_transacao_declarado"),
        F.col("natureza_transacao_codigo"),
        F.col("natureza_transacao_descricao"),
        F.col("bairro"),
        F.col("cep"),
        F.col("area_construida_m2"),

        F.lit(
            "DUPLICIDADE_EXATA_HASH"
        ).alias(
            "motivo_remocao_gold"
        ),

        F.lit(
            VERSAO_REGRA_GOLD
        ).alias(
            "versao_regra_gold"
        ),

        F.lit(
            DATA_HORA_CARGA_GOLD_UTC
        ).cast("timestamp").alias(
            "data_hora_auditoria_utc"
        ),
    )
)

# COMMAND ----------

total_fato_pre_gravacao = df_fato_gold.count()
total_duplicidades_pre_gravacao = (
    df_duplicidades.count()
)

print(
    "Registros que serão mantidos na Gold: "
    f"{total_fato_pre_gravacao:,}"
)
print(
    "Registros enviados para auditoria: "
    f"{total_duplicidades_pre_gravacao:,}"
)

if (
    total_fato_pre_gravacao
    + total_duplicidades_pre_gravacao
    != total_origem
):
    raise ValueError(
        "A classificação entre mantidos e duplicados "
        "não reconciliou com a origem."
    )

print("Classificação reconciliada.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação das tabelas

# COMMAND ----------

(
    df_fato_gold.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("ano_transacao")
    .saveAsTable(TABELA_FATO_GOLD)
)

print(f"Tabela criada: {TABELA_FATO_GOLD}")

# COMMAND ----------

(
    df_duplicidades.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_DUPLICIDADES)
)

print(f"Tabela criada: {TABELA_DUPLICIDADES}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validação após a gravação

# COMMAND ----------

df_fato_delta = spark.table(TABELA_FATO_GOLD)
df_duplicidades_delta = spark.table(
    TABELA_DUPLICIDADES
)

total_fato = df_fato_delta.count()
total_duplicidades = (
    df_duplicidades_delta.count()
)

print(f"Total recebido da Silver: {total_origem:,}")
print(f"Total na fato Gold: {total_fato:,}")
print(
    "Total na auditoria de duplicidades: "
    f"{total_duplicidades:,}"
)

if (
    total_fato
    + total_duplicidades
    != total_origem
):
    raise ValueError(
        "A reconciliação após a gravação falhou."
    )

print("Contagem das tabelas reconciliada.")

# COMMAND ----------

total_hashes_fato = (
    df_fato_delta
    .select("hash_conteudo")
    .distinct()
    .count()
)

print(f"Registros na fato: {total_fato:,}")
print(
    "Hashes distintos na fato: "
    f"{total_hashes_fato:,}"
)

if total_hashes_fato != total_fato:
    raise ValueError(
        "A fato Gold ainda possui hashes duplicados."
    )

print("Unicidade dos hashes validada.")

# COMMAND ----------

duplicidades_sem_mantido = (
    df_duplicidades_delta.alias("d")
    .join(
        df_fato_delta.select(
            F.col("id_registro").alias(
                "id_registro_mantido"
            )
        ).alias("f"),
        on="id_registro_mantido",
        how="left_anti",
    )
    .count()
)

print(
    "Duplicidades sem registro correspondente "
    f"na fato: {duplicidades_sem_mantido:,}"
)

if duplicidades_sem_mantido > 0:
    raise ValueError(
        "Existem duplicidades sem registro "
        "mantido correspondente."
    )

print("Rastreabilidade das duplicidades validada.")

# COMMAND ----------

print("Quantidade de transações por ano:")

display(
    df_fato_delta
    .groupBy("ano_transacao")
    .agg(
        F.count("*").alias(
            "quantidade_transacoes"
        ),
        F.sum(
            "valor_transacao_declarado"
        ).alias(
            "valor_total_transacoes"
        ),
        F.sum(
            F.when(
                F.col(
                    "flag_possui_duplicidade_origem"
                ),
                1,
            ).otherwise(0)
        ).alias(
            "registros_mantidos_com_duplicatas"
        ),
    )
    .orderBy("ano_transacao")
)

# COMMAND ----------

print("Duplicidades removidas por ano de origem:")

display(
    df_duplicidades_delta
    .groupBy("ano_arquivo")
    .agg(
        F.count("*").alias(
            "quantidade_removida"
        ),
        F.sum(
            "valor_transacao_declarado"
        ).alias(
            "valor_duplicado_removido"
        ),
    )
    .orderBy("ano_arquivo")
)

# COMMAND ----------

print("Origens com maior número de duplicidades:")

display(
    df_duplicidades_delta
    .groupBy(
        "arquivo_origem",
        "aba_origem",
    )
    .agg(
        F.count("*").alias(
            "quantidade_removida"
        )
    )
    .orderBy(
        F.desc("quantidade_removida"),
        "arquivo_origem",
        "aba_origem",
    )
    .limit(50)
)

# COMMAND ----------

print("Detalhes da fato Gold:")

display(
    spark.sql(
        f"DESCRIBE DETAIL {TABELA_FATO_GOLD}"
    )
)

# COMMAND ----------

print("Construção da fato Gold concluída.")
print(f"Fato Gold: {TABELA_FATO_GOLD}")
print(
    "Auditoria de duplicidades: "
    f"{TABELA_DUPLICIDADES}"
)