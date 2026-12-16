# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 13 — Transformação Silver do IPTU
# MAGIC
# MAGIC Tratamento dos dados brutos do IPTU,
# MAGIC conversão de datas e números e criação da Silver.

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------

TABELA_BRONZE = (
    "workspace.bronze.iptu_cadastro_raw"
)

TABELA_SILVER = (
    "workspace.silver.iptu_cadastro_tratado"
)

print(f"Origem: {TABELA_BRONZE}")
print(f"Destino: {TABELA_SILVER}")

# COMMAND ----------

df_bronze = spark.table(TABELA_BRONZE)

total_bronze = df_bronze.count()

print(
    f"Total de registros na Bronze: "
    f"{total_bronze:,}"
)

print("Schema da Bronze:")
df_bronze.printSchema()

# COMMAND ----------

def limpar_texto(coluna):
    valor = F.trim(F.col(coluna))

    return (
        F.when(
            valor.isNull()
            | (F.lower(valor) == "")
            | (F.lower(valor) == "null")
            | (F.lower(valor) == "none")
            | (F.lower(valor) == "nan"),
            F.lit(None)
        )
        .otherwise(valor)
    )


def converter_decimal(coluna):
    return F.expr(
        f"""
        try_cast(
            regexp_replace(
                trim(`{coluna}`),
                ',',
                '.'
            ) AS DECIMAL(18,4)
        )
        """
    )


def converter_inteiro(coluna):
    # Primeiro converte para decimal.
    # Isso permite tratar valores como 1,0000.
    # Depois aplica floor para obter o inteiro.
    return F.floor(
        converter_decimal(coluna)
    ).cast("INT")

# COMMAND ----------

# Limpeza dos campos textuais

colunas_textuais = [
    "numero_do_contribuinte",
    "numero_do_condominio",
    "codlog_do_imovel",
    "nome_de_logradouro_do_imovel",
    "numero_do_imovel",
    "complemento_do_imovel",
    "bairro_do_imovel",
    "referencia_do_imovel",
    "cep_do_imovel",
    "tipo_de_uso_do_imovel",
    "tipo_de_padrao_da_construcao",
    "tipo_de_terreno",
    "arquivo_origem",
    "encoding_origem",
    "delimitador_origem",
    "data_ingestao_utc",
]

df_limpo = df_bronze

for coluna in colunas_textuais:
    if coluna in df_limpo.columns:
        df_limpo = df_limpo.withColumn(
            coluna,
            limpar_texto(coluna)
        )

# COMMAND ----------

# Tratamento da data de cadastramento

df_limpo = df_limpo.withColumn(
    "data_do_cadastramento",
    F.coalesce(
        F.to_date(
            F.trim(
                F.col("data_do_cadastramento")
            ),
            "dd/MM/yy"
        ),
        F.to_date(
            F.trim(
                F.col("data_do_cadastramento")
            ),
            "dd/MM/yyyy"
        )
    )
)

# COMMAND ----------

# Campos inteiros

colunas_inteiras = [
    "ano_do_exercicio",
    "numero_da_nl",
    "quantidade_de_esquinas_frentes",
    "ano_da_construcao_corrigido",
    "quantidade_de_pavimentos",
    "ano_de_inicio_da_vida_do_contribuinte",
    "mes_de_inicio_da_vida_do_contribuinte",
    "fase_do_contribuinte",
]

for coluna in colunas_inteiras:
    if coluna in df_limpo.columns:
        df_limpo = df_limpo.withColumn(
            coluna,
            converter_inteiro(coluna)
        )

# COMMAND ----------

# Campos decimais

colunas_decimais = [
    "fracao_ideal",
    "area_do_terreno",
    "area_construida",
    "area_ocupada",
    "valor_do_m2_do_terreno",
    "valor_do_m2_de_construcao",
    "testada_para_calculo",
    "fator_de_obsolescencia",
]

for coluna in colunas_decimais:
    if coluna in df_limpo.columns:
        df_limpo = df_limpo.withColumn(
            coluna,
            converter_decimal(coluna)
        )

# COMMAND ----------

# Garantia do tipo correto do ano de origem

df_limpo = df_limpo.withColumn(
    "ano_arquivo",
    F.col("ano_arquivo").cast("INT")
)

# COMMAND ----------

# Indicadores de qualidade

df_limpo = (
    df_limpo
    .withColumn(
        "sql_valido",
        F.col(
            "numero_do_contribuinte"
        ).rlike(r"^\d{10}-\d$")
    )
    .withColumn(
        "bairro_preenchido",
        (
            F.col("bairro_do_imovel").isNotNull()
            & (
                F.length(
                    F.trim(
                        F.col("bairro_do_imovel")
                    )
                ) > 0
            )
        )
    )
    .withColumn(
        "logradouro_preenchido",
        (
            F.col(
                "nome_de_logradouro_do_imovel"
            ).isNotNull()
            & (
                F.length(
                    F.trim(
                        F.col(
                            "nome_de_logradouro_do_imovel"
                        )
                    )
                ) > 0
            )
        )
    )
    .withColumn(
        "area_construida_valida",
        (
            F.col("area_construida").isNull()
            | (
                F.col("area_construida") >= 0
            )
        )
    )
    .withColumn(
        "valor_m2_construcao_valido",
        (
            F.col(
                "valor_do_m2_de_construcao"
            ).isNull()
            | (
                F.col(
                    "valor_do_m2_de_construcao"
                ) >= 0
            )
        )
    )
)

# COMMAND ----------

# Seleção da estrutura final da Silver

colunas_silver = [
    "numero_do_contribuinte",
    "ano_do_exercicio",
    "numero_da_nl",
    "data_do_cadastramento",
    "numero_do_condominio",
    "codlog_do_imovel",
    "nome_de_logradouro_do_imovel",
    "numero_do_imovel",
    "complemento_do_imovel",
    "bairro_do_imovel",
    "referencia_do_imovel",
    "cep_do_imovel",
    "quantidade_de_esquinas_frentes",
    "fracao_ideal",
    "area_do_terreno",
    "area_construida",
    "area_ocupada",
    "valor_do_m2_do_terreno",
    "valor_do_m2_de_construcao",
    "ano_da_construcao_corrigido",
    "quantidade_de_pavimentos",
    "testada_para_calculo",
    "tipo_de_uso_do_imovel",
    "tipo_de_padrao_da_construcao",
    "tipo_de_terreno",
    "fator_de_obsolescencia",
    "ano_de_inicio_da_vida_do_contribuinte",
    "mes_de_inicio_da_vida_do_contribuinte",
    "fase_do_contribuinte",
    "ano_arquivo",
    "arquivo_origem",
    "encoding_origem",
    "delimitador_origem",
    "data_ingestao_utc",
    "sql_valido",
    "bairro_preenchido",
    "logradouro_preenchido",
    "area_construida_valida",
    "valor_m2_construcao_valido",
]

colunas_existentes = [
    coluna
    for coluna in colunas_silver
    if coluna in df_limpo.columns
]

df_silver = df_limpo.select(
    *colunas_existentes
)

# COMMAND ----------

# Criação da tabela Silver

(
    df_silver.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("ano_arquivo")
    .saveAsTable(TABELA_SILVER)
)

print(
    f"Tabela Silver criada: "
    f"{TABELA_SILVER}"
)

# COMMAND ----------

# Validação Bronze x Silver

total_silver = spark.table(
    TABELA_SILVER
).count()

print(
    f"Total da Bronze: "
    f"{total_bronze:,}"
)

print(
    f"Total da Silver: "
    f"{total_silver:,}"
)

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

# Indicadores de qualidade

df_qualidade = (
    spark.table(TABELA_SILVER)
    .agg(
        F.count("*").alias(
            "total_registros"
        ),
        F.sum(
            F.when(
                ~F.col("sql_valido"),
                1
            ).otherwise(0)
        ).alias("sql_invalido"),
        F.sum(
            F.when(
                ~F.col("bairro_preenchido"),
                1
            ).otherwise(0)
        ).alias("bairro_ausente"),
        F.sum(
            F.when(
                ~F.col("logradouro_preenchido"),
                1
            ).otherwise(0)
        ).alias("logradouro_ausente"),
        F.sum(
            F.when(
                ~F.col("area_construida_valida"),
                1
            ).otherwise(0)
        ).alias(
            "area_construida_invalida"
        ),
        F.sum(
            F.when(
                ~F.col(
                    "valor_m2_construcao_valido"
                ),
                1
            ).otherwise(0)
        ).alias(
            "valor_m2_invalido"
        ),
    )
)

display(df_qualidade)

# COMMAND ----------

# Distribuição por ano

df_por_ano = (
    spark.table(TABELA_SILVER)
    .groupBy("ano_arquivo")
    .count()
    .orderBy("ano_arquivo")
)

display(df_por_ano)

# COMMAND ----------

# Amostra final

display(
    spark.table(TABELA_SILVER).limit(10)
)

# COMMAND ----------

print(
    "Transformação Silver do IPTU "
    "concluída com sucesso."
)

print(
    f"Tabela criada: {TABELA_SILVER}"
)