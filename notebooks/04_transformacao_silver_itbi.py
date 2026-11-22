# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Transformação Silver do ITBI
# MAGIC
# MAGIC Este notebook:
# MAGIC
# MAGIC - lê a tabela Delta Bronze;
# MAGIC - converte datas e valores com tolerância a dados inválidos;
# MAGIC - padroniza SQL, CEP e textos;
# MAGIC - classifica a coluna extra de ACC;
# MAGIC - cria indicadores de qualidade;
# MAGIC - grava a tabela Delta Silver;
# MAGIC - mantém a rastreabilidade até a linha original do Excel.

# COMMAND ----------

from datetime import datetime, timezone
from functools import reduce

from pyspark.sql import functions as F

TABELA_BRONZE = "workspace.bronze.itbi_transacoes_raw"
TABELA_SILVER = "workspace.silver.itbi_transacoes_tratadas"
VERSAO_REGRA_SILVER = "v1"

DATA_HORA_TRANSFORMACAO_UTC = datetime.now(
    timezone.utc
).replace(tzinfo=None)

print(f"Tabela de origem: {TABELA_BRONZE}")
print(f"Tabela de destino: {TABELA_SILVER}")
print(f"Versão das regras: {VERSAO_REGRA_SILVER}")

# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.silver")

df_bronze = spark.table(TABELA_BRONZE)

total_bronze = df_bronze.count()

print(f"Registros disponíveis na Bronze: {total_bronze:,}")

if total_bronze == 0:
    raise ValueError("A tabela Bronze está vazia.")

# COMMAND ----------

def texto_presente(nome_coluna):
    return (
        F.col(nome_coluna).isNotNull()
        & (F.trim(F.col(nome_coluna)) != "")
    )


def texto_padronizado(
    nome_coluna,
    converter_maiusculo=True,
):
    texto = F.trim(
        F.regexp_replace(
            F.col(nome_coluna),
            r"\s+",
            " ",
        )
    )

    texto = F.when(
        texto.isNull() | (texto == ""),
        F.lit(None),
    ).otherwise(texto)

    if converter_maiusculo:
        texto = F.upper(texto)

    return texto


def identificador_numerico(
    nome_coluna,
    tamanho=None,
):
    valor_sem_decimal = F.regexp_replace(
        F.trim(F.col(nome_coluna)),
        r"\.0+$",
        "",
    )

    somente_digitos = F.regexp_replace(
        valor_sem_decimal,
        r"[^0-9]",
        "",
    )

    resultado = F.when(
        F.length(somente_digitos) == 0,
        F.lit(None),
    ).otherwise(somente_digitos)

    if tamanho is not None:
        resultado = (
            F.when(
                resultado.isNull(),
                F.lit(None),
            )
            .when(
                F.length(resultado) < tamanho,
                F.lpad(
                    resultado,
                    tamanho,
                    "0",
                ),
            )
            .otherwise(resultado)
        )

    return resultado


def try_decimal(
    nome_coluna,
    tipo_decimal,
):
    return F.expr(
        f"try_cast(`{nome_coluna}` as {tipo_decimal})"
    )


def try_inteiro_de_decimal(nome_coluna):
    return F.expr(
        f"""
        cast(
            try_cast(`{nome_coluna}` as double)
            as int
        )
        """
    )


def try_long_de_decimal(nome_coluna):
    return F.expr(
        f"""
        cast(
            try_cast(`{nome_coluna}` as double)
            as bigint
        )
        """
    )


def try_data(nome_coluna):
    return F.expr(
        f"""
        cast(
            try_cast(`{nome_coluna}` as timestamp)
            as date
        )
        """
    )

# COMMAND ----------

mapa_meses = F.create_map(
    *[
        item
        for mes, numero in {
            "JAN": 1,
            "FEV": 2,
            "MAR": 3,
            "ABR": 4,
            "MAI": 5,
            "JUN": 6,
            "JUL": 7,
            "AGO": 8,
            "SET": 9,
            "OUT": 10,
            "NOV": 11,
            "DEZ": 12,
        }.items()
        for item in (
            F.lit(mes),
            F.lit(numero),
        )
    ]
)

# COMMAND ----------

df_trabalho = (
    df_bronze

    # Identificação do imóvel
    .withColumn(
        "_numero_cadastro_sql",
        identificador_numerico(
            "numero_cadastro_sql",
            tamanho=11,
        ),
    )
    .withColumn(
        "_nome_logradouro",
        texto_padronizado("nome_logradouro"),
    )
    .withColumn(
        "_numero_imovel",
        try_long_de_decimal("numero_imovel"),
    )
    .withColumn(
        "_complemento",
        texto_padronizado("complemento"),
    )
    .withColumn(
        "_bairro",
        texto_padronizado("bairro"),
    )
    .withColumn(
        "_referencia",
        texto_padronizado("referencia"),
    )
    .withColumn(
        "_cep",
        identificador_numerico(
            "cep",
            tamanho=8,
        ),
    )

    # Natureza da transação
    .withColumn(
        "_natureza_transacao",
        texto_padronizado("natureza_transacao"),
    )
    .withColumn(
        "_natureza_transacao_codigo",
        F.expr(
            """
            try_cast(
                regexp_extract(
                    natureza_transacao,
                    '^\\\\s*([0-9]+)',
                    1
                )
                as int
            )
            """
        ),
    )
    .withColumn(
        "_natureza_transacao_descricao",
        F.upper(
            F.trim(
                F.regexp_replace(
                    F.col("natureza_transacao"),
                    r"^\s*[0-9]+\s*[\.-]\s*",
                    "",
                )
            )
        ),
    )

    # Valores e data da transação
    .withColumn(
        "_valor_transacao_declarado",
        try_decimal(
            "valor_transacao_declarado",
            "decimal(20,2)",
        ),
    )
    .withColumn(
        "_data_transacao",
        try_data("data_transacao"),
    )
    .withColumn(
        "_valor_venal_referencia",
        try_decimal(
            "valor_venal_referencia",
            "decimal(20,2)",
        ),
    )
    .withColumn(
        "_proporcao_transmitida_percentual",
        try_decimal(
            "proporcao_transmitida_percentual",
            "decimal(12,6)",
        ),
    )
    .withColumn(
        "_valor_venal_referencia_proporcional",
        try_decimal(
            "valor_venal_referencia_proporcional",
            "decimal(20,4)",
        ),
    )
    .withColumn(
        "_base_calculo_adotada",
        try_decimal(
            "base_calculo_adotada",
            "decimal(20,2)",
        ),
    )

    # Financiamento
    .withColumn(
        "_tipo_financiamento",
        texto_padronizado("tipo_financiamento"),
    )
    .withColumn(
        "_tipo_financiamento_codigo",
        F.expr(
            """
            try_cast(
                regexp_extract(
                    tipo_financiamento,
                    '^\\\\s*([0-9]+)',
                    1
                )
                as int
            )
            """
        ),
    )
    .withColumn(
        "_tipo_financiamento_descricao",
        F.upper(
            F.trim(
                F.regexp_replace(
                    F.col("tipo_financiamento"),
                    r"^\s*[0-9]+\s*[\.-]\s*",
                    "",
                )
            )
        ),
    )
    .withColumn(
        "_valor_financiado",
        try_decimal(
            "valor_financiado",
            "decimal(20,2)",
        ),
    )

    # Registro do imóvel
    .withColumn(
        "_cartorio_registro",
        texto_padronizado("cartorio_registro"),
    )
    .withColumn(
        "_matricula_imovel",
        identificador_numerico(
            "matricula_imovel"
        ),
    )
    .withColumn(
        "_situacao_sql",
        texto_padronizado("situacao_sql"),
    )

    # Características físicas
    .withColumn(
        "_area_terreno_m2",
        try_decimal(
            "area_terreno_m2",
            "decimal(18,4)",
        ),
    )
    .withColumn(
        "_testada_m",
        try_decimal(
            "testada_m",
            "decimal(18,4)",
        ),
    )
    .withColumn(
        "_fracao_ideal",
        try_decimal(
            "fracao_ideal",
            "decimal(18,8)",
        ),
    )
    .withColumn(
        "_area_construida_m2",
        try_decimal(
            "area_construida_m2",
            "decimal(18,4)",
        ),
    )
    .withColumn(
        "_uso_iptu",
        try_inteiro_de_decimal("uso_iptu"),
    )
    .withColumn(
        "_descricao_uso_iptu",
        texto_padronizado(
            "descricao_uso_iptu"
        ),
    )
    .withColumn(
        "_padrao_iptu",
        try_inteiro_de_decimal("padrao_iptu"),
    )
    .withColumn(
        "_descricao_padrao_iptu",
        texto_padronizado(
            "descricao_padrao_iptu"
        ),
    )
    .withColumn(
        "_acc_iptu",
        try_inteiro_de_decimal("acc_iptu"),
    )
    .withColumn(
        "_acc_iptu_extra",
        try_inteiro_de_decimal(
            "valor_extra_29"
        ),
    )

    # Mês indicado pela aba do Excel
    .withColumn(
        "_mes_aba_numero",
        mapa_meses[F.col("mes_aba")],
    )
)

# COMMAND ----------

df_trabalho = (
    df_trabalho
    .withColumn(
        "_status_acc_iptu",
        F.when(
            F.col("_acc_iptu_extra").isNull(),
            F.lit("NAO_APLICAVEL"),
        )
        .when(
            F.col("_acc_iptu").isNull(),
            F.lit("ALTERNATIVO"),
        )
        .when(
            F.col("_acc_iptu")
            == F.col("_acc_iptu_extra"),
            F.lit("DUPLICADO"),
        )
        .otherwise(F.lit("CONFLITO")),
    )
    .withColumn(
        "_acc_iptu_referencia",
        F.coalesce(
            F.col("_acc_iptu"),
            F.col("_acc_iptu_extra"),
        ),
    )
)

# COMMAND ----------

campos_tipados = [
    (
        "numero_imovel",
        "_numero_imovel",
    ),
    (
        "valor_transacao_declarado",
        "_valor_transacao_declarado",
    ),
    (
        "data_transacao",
        "_data_transacao",
    ),
    (
        "valor_venal_referencia",
        "_valor_venal_referencia",
    ),
    (
        "proporcao_transmitida_percentual",
        "_proporcao_transmitida_percentual",
    ),
    (
        "valor_venal_referencia_proporcional",
        "_valor_venal_referencia_proporcional",
    ),
    (
        "base_calculo_adotada",
        "_base_calculo_adotada",
    ),
    (
        "valor_financiado",
        "_valor_financiado",
    ),
    (
        "area_terreno_m2",
        "_area_terreno_m2",
    ),
    (
        "testada_m",
        "_testada_m",
    ),
    (
        "fracao_ideal",
        "_fracao_ideal",
    ),
    (
        "area_construida_m2",
        "_area_construida_m2",
    ),
    (
        "uso_iptu",
        "_uso_iptu",
    ),
    (
        "padrao_iptu",
        "_padrao_iptu",
    ),
    (
        "acc_iptu",
        "_acc_iptu",
    ),
    (
        "valor_extra_29",
        "_acc_iptu_extra",
    ),
]

expressoes_falha = [
    F.when(
        texto_presente(coluna_bruta)
        & F.col(coluna_tipificada).isNull(),
        F.lit(1),
    ).otherwise(F.lit(0))
    for coluna_bruta, coluna_tipificada
    in campos_tipados
]

df_trabalho = df_trabalho.withColumn(
    "_quantidade_falhas_tipagem",
    reduce(
        lambda acumulado, item:
            acumulado + item,
        expressoes_falha,
    ),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Diagnóstico de datas inválidas
# MAGIC
# MAGIC Valores inválidos são convertidos para nulo na Silver,
# MAGIC mas permanecem preservados na Bronze.

# COMMAND ----------

df_datas_invalidas = (
    df_trabalho
    .filter(
        texto_presente("data_transacao")
        & F.col("_data_transacao").isNull()
    )
)

quantidade_datas_invalidas = (
    df_datas_invalidas.count()
)

print(
    "Quantidade de registros com data inválida: "
    f"{quantidade_datas_invalidas:,}"
)

display(
    df_datas_invalidas
    .select(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
        "numero_cadastro_sql",
        "nome_logradouro",
        "natureza_transacao",
        "valor_transacao_declarado",
        "data_transacao",
        "valor_venal_referencia",
        "base_calculo_adotada",
    )
    .orderBy(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
    )
    .limit(100)
)

# COMMAND ----------

colunas_brutas_hash = [
    "numero_cadastro_sql",
    "nome_logradouro",
    "numero_imovel",
    "complemento",
    "bairro",
    "referencia",
    "cep",
    "natureza_transacao",
    "valor_transacao_declarado",
    "data_transacao",
    "valor_venal_referencia",
    "proporcao_transmitida_percentual",
    "valor_venal_referencia_proporcional",
    "base_calculo_adotada",
    "tipo_financiamento",
    "valor_financiado",
    "cartorio_registro",
    "matricula_imovel",
    "situacao_sql",
    "area_terreno_m2",
    "testada_m",
    "fracao_ideal",
    "area_construida_m2",
    "uso_iptu",
    "descricao_uso_iptu",
    "padrao_iptu",
    "descricao_padrao_iptu",
    "acc_iptu",
    "valor_extra_29",
]

hash_conteudo = F.sha2(
    F.concat_ws(
        "||",
        *[
            F.coalesce(
                F.col(nome_coluna).cast("string"),
                F.lit("<NULL>"),
            )
            for nome_coluna in colunas_brutas_hash
        ],
    ),
    256,
)

id_registro = F.sha2(
    F.concat_ws(
        "||",
        F.col("arquivo_origem"),
        F.col("aba_origem"),
        F.col(
            "numero_linha_origem"
        ).cast("string"),
    ),
    256,
)

# COMMAND ----------

df_silver = df_trabalho.select(
    id_registro.alias("id_registro"),
    hash_conteudo.alias("hash_conteudo"),

    F.col("_numero_cadastro_sql").alias(
        "numero_cadastro_sql"
    ),
    F.col("_nome_logradouro").alias(
        "nome_logradouro"
    ),
    F.col("_numero_imovel").alias(
        "numero_imovel"
    ),
    F.col("_complemento").alias(
        "complemento"
    ),
    F.col("_bairro").alias("bairro"),
    F.col("_referencia").alias("referencia"),
    F.col("_cep").alias("cep"),

    F.col("_natureza_transacao").alias(
        "natureza_transacao"
    ),
    F.col("_natureza_transacao_codigo").alias(
        "natureza_transacao_codigo"
    ),
    F.col("_natureza_transacao_descricao").alias(
        "natureza_transacao_descricao"
    ),

    F.col("_valor_transacao_declarado").alias(
        "valor_transacao_declarado"
    ),
    F.col("_data_transacao").alias(
        "data_transacao"
    ),
    F.year("_data_transacao").alias(
        "ano_transacao"
    ),
    F.month("_data_transacao").alias(
        "mes_transacao"
    ),
    F.col("_valor_venal_referencia").alias(
        "valor_venal_referencia"
    ),
    F.col(
        "_proporcao_transmitida_percentual"
    ).alias(
        "proporcao_transmitida_percentual"
    ),
    F.col(
        "_valor_venal_referencia_proporcional"
    ).alias(
        "valor_venal_referencia_proporcional"
    ),
    F.col("_base_calculo_adotada").alias(
        "base_calculo_adotada"
    ),

    F.col("_tipo_financiamento").alias(
        "tipo_financiamento"
    ),
    F.col("_tipo_financiamento_codigo").alias(
        "tipo_financiamento_codigo"
    ),
    F.col(
        "_tipo_financiamento_descricao"
    ).alias(
        "tipo_financiamento_descricao"
    ),
    F.col("_valor_financiado").alias(
        "valor_financiado"
    ),

    F.col("_cartorio_registro").alias(
        "cartorio_registro"
    ),
    F.col("_matricula_imovel").alias(
        "matricula_imovel"
    ),
    F.col("_situacao_sql").alias(
        "situacao_sql"
    ),

    F.col("_area_terreno_m2").alias(
        "area_terreno_m2"
    ),
    F.col("_testada_m").alias("testada_m"),
    F.col("_fracao_ideal").alias(
        "fracao_ideal"
    ),
    F.col("_area_construida_m2").alias(
        "area_construida_m2"
    ),
    F.col("_uso_iptu").alias("uso_iptu"),
    F.col("_descricao_uso_iptu").alias(
        "descricao_uso_iptu"
    ),
    F.col("_padrao_iptu").alias(
        "padrao_iptu"
    ),
    F.col("_descricao_padrao_iptu").alias(
        "descricao_padrao_iptu"
    ),
    F.col("_acc_iptu").alias("acc_iptu"),
    F.col("_acc_iptu_extra").alias(
        "acc_iptu_extra"
    ),
    F.col("_acc_iptu_referencia").alias(
        "acc_iptu_referencia"
    ),
    F.col("_status_acc_iptu").alias(
        "status_acc_iptu"
    ),

    F.col("arquivo_origem"),
    F.col("aba_origem"),
    F.col("ano_arquivo"),
    F.col("mes_aba"),
    F.col("_mes_aba_numero").alias(
        "mes_aba_numero"
    ),
    F.col("numero_linha_origem"),
    F.col("quantidade_colunas_origem"),
    F.col("id_lote_ingestao"),
    F.col("data_hora_ingestao_utc"),

    (
        F.col("_numero_cadastro_sql").isNotNull()
        & (
            F.length(
                F.col("_numero_cadastro_sql")
            ) == 11
        )
    ).alias("flag_sql_11_digitos"),

    (
        F.col("_cep").isNotNull()
        & (
            F.length(F.col("_cep")) == 8
        )
    ).alias("flag_cep_8_digitos"),

    F.col("_data_transacao").isNotNull().alias(
        "flag_data_transacao_valida"
    ),

    (
        F.col("_data_transacao").isNotNull()
        & (
            F.year(F.col("_data_transacao"))
            != F.col("ano_arquivo")
        )
    ).alias(
        "flag_data_ano_diferente_arquivo"
    ),

    (
        F.col("_data_transacao").isNotNull()
        & F.col("_mes_aba_numero").isNotNull()
        & (
            F.month(F.col("_data_transacao"))
            != F.col("_mes_aba_numero")
        )
    ).alias(
        "flag_data_mes_diferente_aba"
    ),

    (
        F.col(
            "_valor_transacao_declarado"
        ).isNotNull()
        & (
            F.col(
                "_valor_transacao_declarado"
            ) > F.lit(0)
        )
    ).alias(
        "flag_valor_transacao_positivo"
    ),

    (
        F.col("_status_acc_iptu")
        == F.lit("CONFLITO")
    ).alias("flag_acc_iptu_conflito"),

    F.col("_quantidade_falhas_tipagem").alias(
        "quantidade_falhas_tipagem"
    ),

    F.lit(VERSAO_REGRA_SILVER).alias(
        "versao_regra_silver"
    ),

    F.lit(
        DATA_HORA_TRANSFORMACAO_UTC
    ).cast("timestamp").alias(
        "data_hora_transformacao_utc"
    ),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação da tabela Delta Silver

# COMMAND ----------

(
    df_silver.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("ano_arquivo")
    .saveAsTable(TABELA_SILVER)
)

print(f"Tabela Silver gravada: {TABELA_SILVER}")

# COMMAND ----------

df_silver_delta = spark.table(TABELA_SILVER)

total_silver = df_silver_delta.count()

print(f"Total da Bronze: {total_bronze:,}")
print(f"Total da Silver: {total_silver:,}")

if total_bronze != total_silver:
    raise ValueError(
        "A quantidade de registros da Silver "
        "é diferente da quantidade da Bronze."
    )

print("Contagem entre Bronze e Silver validada.")

# COMMAND ----------

total_ids = (
    df_silver_delta
    .select("id_registro")
    .distinct()
    .count()
)

print(f"Registros na Silver: {total_silver:,}")
print(f"IDs distintos: {total_ids:,}")

if total_ids != total_silver:
    raise ValueError(
        "Foram encontrados IDs de "
        "rastreabilidade duplicados."
    )

print("IDs de rastreabilidade validados.")

# COMMAND ----------

print("Resumo de qualidade por ano:")

display(
    df_silver_delta
    .groupBy("ano_arquivo")
    .agg(
        F.count("*").alias(
            "quantidade_registros"
        ),

        F.sum(
            F.when(
                ~F.col("flag_sql_11_digitos"),
                1,
            ).otherwise(0)
        ).alias("sql_invalido"),

        F.sum(
            F.when(
                ~F.col("flag_cep_8_digitos"),
                1,
            ).otherwise(0)
        ).alias("cep_invalido"),

        F.sum(
            F.when(
                ~F.col(
                    "flag_data_transacao_valida"
                ),
                1,
            ).otherwise(0)
        ).alias("data_invalida"),

        F.sum(
            F.when(
                F.col(
                    "flag_data_ano_diferente_arquivo"
                ),
                1,
            ).otherwise(0)
        ).alias("data_ano_diferente"),

        F.sum(
            F.when(
                F.col(
                    "flag_data_mes_diferente_aba"
                ),
                1,
            ).otherwise(0)
        ).alias("data_mes_diferente"),

        F.sum(
            F.when(
                F.col(
                    "quantidade_falhas_tipagem"
                ) > 0,
                1,
            ).otherwise(0)
        ).alias(
            "registros_com_falha_tipagem"
        ),

        F.sum(
            "quantidade_falhas_tipagem"
        ).alias("total_falhas_tipagem"),
    )
    .orderBy("ano_arquivo")
)

# COMMAND ----------

print("Classificação da coluna extra ACC:")

display(
    df_silver_delta
    .groupBy("status_acc_iptu")
    .count()
    .orderBy("status_acc_iptu")
)

# COMMAND ----------

print("Registros com conflito no ACC:")

display(
    df_silver_delta
    .filter(
        F.col("flag_acc_iptu_conflito")
    )
    .select(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
        "numero_cadastro_sql",
        "acc_iptu",
        "acc_iptu_extra",
        "acc_iptu_referencia",
        "status_acc_iptu",
    )
    .orderBy(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
    )
)

# COMMAND ----------

print("Distribuição das falhas de tipagem:")

display(
    df_silver_delta
    .groupBy("quantidade_falhas_tipagem")
    .count()
    .orderBy("quantidade_falhas_tipagem")
)

# COMMAND ----------

print("Detalhes da tabela Silver:")

display(
    spark.sql(
        f"DESCRIBE DETAIL {TABELA_SILVER}"
    )
)

# COMMAND ----------

print("Transformação Silver concluída com sucesso.")
print(f"Tabela criada: {TABELA_SILVER}")