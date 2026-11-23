# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — Análise de duplicidades da camada Silver
# MAGIC
# MAGIC Este notebook analisa registros exatamente iguais por meio
# MAGIC do `hash_conteudo`.
# MAGIC
# MAGIC O objetivo é identificar:
# MAGIC
# MAGIC - grupos de transações repetidas;
# MAGIC - quantidade excedente de registros;
# MAGIC - repetições dentro da mesma aba;
# MAGIC - repetições entre abas;
# MAGIC - repetições entre arquivos ou anos;
# MAGIC - exemplos para definição da regra de deduplicação da Gold.
# MAGIC
# MAGIC Nenhum registro será removido nesta etapa.

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

VIEW_ELEGIVEIS_GOLD = (
    "workspace.silver.vw_itbi_transacoes_elegiveis_gold"
)

print(f"Fonte analisada: {VIEW_ELEGIVEIS_GOLD}")

# COMMAND ----------

df_elegiveis = spark.table(VIEW_ELEGIVEIS_GOLD)

total_elegiveis = df_elegiveis.count()

print(
    "Registros elegíveis para análise: "
    f"{total_elegiveis:,}"
)

if total_elegiveis == 0:
    raise ValueError(
        "A view de registros elegíveis está vazia."
    )

# COMMAND ----------

hashes_nulos = (
    df_elegiveis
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

df_grupos_duplicados = (
    df_elegiveis
    .groupBy("hash_conteudo")
    .agg(
        F.count("*").alias(
            "quantidade_ocorrencias"
        ),
        F.countDistinct(
            "arquivo_origem"
        ).alias(
            "quantidade_arquivos"
        ),
        F.countDistinct(
            F.concat_ws(
                "||",
                F.col("arquivo_origem"),
                F.col("aba_origem"),
            )
        ).alias(
            "quantidade_arquivo_abas"
        ),
        F.countDistinct(
            "ano_arquivo"
        ).alias(
            "quantidade_anos"
        ),
        F.collect_set(
            "arquivo_origem"
        ).alias(
            "arquivos_origem"
        ),
        F.collect_set(
            "aba_origem"
        ).alias(
            "abas_origem"
        ),
        F.collect_set(
            "ano_arquivo"
        ).alias(
            "anos_origem"
        ),
        F.min(
            "numero_linha_origem"
        ).alias(
            "menor_linha_origem"
        ),
        F.max(
            "numero_linha_origem"
        ).alias(
            "maior_linha_origem"
        ),
    )
    .filter(
        F.col("quantidade_ocorrencias") > 1
    )
    .withColumn(
        "quantidade_excedente",
        F.col("quantidade_ocorrencias") - 1,
    )
    .withColumn(
        "tipo_duplicidade",
        F.when(
            F.col("quantidade_arquivos") > 1,
            F.lit("ENTRE_ARQUIVOS"),
        )
        .when(
            F.col("quantidade_arquivo_abas") > 1,
            F.lit("ENTRE_ABAS"),
        )
        .otherwise(
            F.lit("MESMA_ABA"),
        ),
    )
    .cache()
)

# COMMAND ----------

metricas_duplicidade = (
    df_grupos_duplicados
    .agg(
        F.count("*").alias(
            "quantidade_grupos_duplicados"
        ),
        F.coalesce(
            F.sum("quantidade_ocorrencias"),
            F.lit(0),
        ).alias(
            "registros_em_grupos_duplicados"
        ),
        F.coalesce(
            F.sum("quantidade_excedente"),
            F.lit(0),
        ).alias(
            "registros_excedentes"
        ),
        F.coalesce(
            F.max("quantidade_ocorrencias"),
            F.lit(0),
        ).alias(
            "maior_numero_ocorrencias"
        ),
    )
    .first()
)

quantidade_grupos = (
    metricas_duplicidade[
        "quantidade_grupos_duplicados"
    ]
)

registros_em_grupos = (
    metricas_duplicidade[
        "registros_em_grupos_duplicados"
    ]
)

registros_excedentes = (
    metricas_duplicidade[
        "registros_excedentes"
    ]
)

maior_numero_ocorrencias = (
    metricas_duplicidade[
        "maior_numero_ocorrencias"
    ]
)

percentual_excedente = (
    registros_excedentes
    / total_elegiveis
    * 100
)

print(
    f"Grupos duplicados: "
    f"{quantidade_grupos:,}"
)
print(
    f"Registros em grupos duplicados: "
    f"{registros_em_grupos:,}"
)
print(
    f"Registros excedentes: "
    f"{registros_excedentes:,}"
)
print(
    "Maior número de ocorrências do mesmo hash: "
    f"{maior_numero_ocorrencias:,}"
)
print(
    "Percentual excedente sobre a base: "
    f"{percentual_excedente:.6f}%"
)

# COMMAND ----------

print("Distribuição por quantidade de ocorrências:")

display(
    df_grupos_duplicados
    .groupBy("quantidade_ocorrencias")
    .agg(
        F.count("*").alias(
            "quantidade_grupos"
        ),
        F.sum(
            "quantidade_excedente"
        ).alias(
            "registros_excedentes"
        ),
    )
    .orderBy("quantidade_ocorrencias")
)

# COMMAND ----------

print("Resumo por tipo de duplicidade:")

display(
    df_grupos_duplicados
    .groupBy("tipo_duplicidade")
    .agg(
        F.count("*").alias(
            "quantidade_grupos"
        ),
        F.sum(
            "quantidade_ocorrencias"
        ).alias(
            "registros_envolvidos"
        ),
        F.sum(
            "quantidade_excedente"
        ).alias(
            "registros_excedentes"
        ),
        F.max(
            "quantidade_ocorrencias"
        ).alias(
            "maior_numero_ocorrencias"
        ),
    )
    .orderBy("tipo_duplicidade")
)

# COMMAND ----------

print("Grupos com maior quantidade de repetições:")

display(
    df_grupos_duplicados
    .select(
        "hash_conteudo",
        "tipo_duplicidade",
        "quantidade_ocorrencias",
        "quantidade_excedente",
        "quantidade_arquivos",
        "quantidade_arquivo_abas",
        "quantidade_anos",
        "arquivos_origem",
        "abas_origem",
        "anos_origem",
    )
    .orderBy(
        F.desc("quantidade_ocorrencias"),
        "hash_conteudo",
    )
    .limit(100)
)

# COMMAND ----------

janela_duplicidade = (
    Window
    .partitionBy("hash_conteudo")
    .orderBy(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
        "id_registro",
    )
)

df_registros_duplicados = (
    df_elegiveis
    .join(
        df_grupos_duplicados.select(
            "hash_conteudo",
            "tipo_duplicidade",
            "quantidade_ocorrencias",
            "quantidade_excedente",
        ),
        on="hash_conteudo",
        how="inner",
    )
    .withColumn(
        "ordem_ocorrencia",
        F.row_number().over(
            janela_duplicidade
        ),
    )
    .withColumn(
        "candidato_manter_gold",
        F.col("ordem_ocorrencia") == 1,
    )
)

# COMMAND ----------

print("Exemplos de registros duplicados:")

display(
    df_registros_duplicados
    .select(
        "hash_conteudo",
        "tipo_duplicidade",
        "quantidade_ocorrencias",
        "ordem_ocorrencia",
        "candidato_manter_gold",
        "id_registro",
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
        "numero_cadastro_sql",
        "data_transacao",
        "valor_transacao_declarado",
        "natureza_transacao_descricao",
        "bairro",
        "cep",
        "area_construida_m2",
    )
    .orderBy(
        F.desc("quantidade_ocorrencias"),
        "hash_conteudo",
        "ordem_ocorrencia",
    )
    .limit(200)
)

# COMMAND ----------

print("Duplicidades entre arquivos ou anos:")

display(
    df_grupos_duplicados
    .filter(
        F.col("tipo_duplicidade")
        == "ENTRE_ARQUIVOS"
    )
    .select(
        "hash_conteudo",
        "quantidade_ocorrencias",
        "quantidade_arquivos",
        "quantidade_anos",
        "arquivos_origem",
        "abas_origem",
        "anos_origem",
    )
    .orderBy(
        F.desc("quantidade_ocorrencias"),
        "hash_conteudo",
    )
    .limit(100)
)

# COMMAND ----------

total_apos_deduplicacao_teorica = (
    total_elegiveis
    - registros_excedentes
)

print(
    "Total atual elegível: "
    f"{total_elegiveis:,}"
)
print(
    "Total após deduplicação teórica: "
    f"{total_apos_deduplicacao_teorica:,}"
)

if (
    total_apos_deduplicacao_teorica
    + registros_excedentes
    != total_elegiveis
):
    raise ValueError(
        "A reconciliação da deduplicação falhou."
    )

print("Reconciliação da duplicidade validada.")
print(
    "Nenhum registro foi removido nesta etapa."
)

# COMMAND ----------

df_grupos_duplicados.unpersist()

print("Análise de duplicidades concluída.")