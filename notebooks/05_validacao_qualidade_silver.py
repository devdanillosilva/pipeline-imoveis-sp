# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Validação de qualidade da camada Silver
# MAGIC
# MAGIC Este notebook:
# MAGIC
# MAGIC - compara os valores brutos da Bronze com os valores tipados da Silver;
# MAGIC - identifica exatamente quais campos falharam;
# MAGIC - classifica registros com estrutura deslocada;
# MAGIC - preserva falhas isoladas para análises que não dependam do campo;
# MAGIC - cria uma tabela de exceções;
# MAGIC - cria uma view com os registros elegíveis para a Gold.

# COMMAND ----------

from pyspark.sql import functions as F

TABELA_BRONZE = "workspace.bronze.itbi_transacoes_raw"
TABELA_SILVER = "workspace.silver.itbi_transacoes_tratadas"

TABELA_EXCECOES = (
    "workspace.silver.itbi_excecoes_qualidade"
)

VIEW_ELEGIVEIS_GOLD = (
    "workspace.silver.vw_itbi_transacoes_elegiveis_gold"
)

print(f"Bronze: {TABELA_BRONZE}")
print(f"Silver: {TABELA_SILVER}")
print(f"Exceções: {TABELA_EXCECOES}")
print(f"View Gold: {VIEW_ELEGIVEIS_GOLD}")

# COMMAND ----------

df_bronze = spark.table(TABELA_BRONZE).alias("b")
df_silver = spark.table(TABELA_SILVER).alias("s")

total_bronze = df_bronze.count()
total_silver = df_silver.count()

print(f"Total Bronze: {total_bronze:,}")
print(f"Total Silver: {total_silver:,}")

if total_bronze != total_silver:
    raise ValueError(
        "Bronze e Silver possuem quantidades diferentes."
    )

# COMMAND ----------

def valor_bruto_presente(nome_coluna):
    return (
        F.col(f"b.{nome_coluna}").isNotNull()
        & (
            F.trim(
                F.col(f"b.{nome_coluna}")
            ) != ""
        )
    )


def falha_tipagem(
    coluna_bronze,
    coluna_silver,
    nome_falha,
):
    return F.when(
        valor_bruto_presente(coluna_bronze)
        & F.col(f"s.{coluna_silver}").isNull(),
        F.lit(nome_falha),
    )

# COMMAND ----------

mapeamento_tipagem = [
    (
        "numero_imovel",
        "numero_imovel",
        "numero_imovel",
    ),
    (
        "valor_transacao_declarado",
        "valor_transacao_declarado",
        "valor_transacao_declarado",
    ),
    (
        "data_transacao",
        "data_transacao",
        "data_transacao",
    ),
    (
        "valor_venal_referencia",
        "valor_venal_referencia",
        "valor_venal_referencia",
    ),
    (
        "proporcao_transmitida_percentual",
        "proporcao_transmitida_percentual",
        "proporcao_transmitida_percentual",
    ),
    (
        "valor_venal_referencia_proporcional",
        "valor_venal_referencia_proporcional",
        "valor_venal_referencia_proporcional",
    ),
    (
        "base_calculo_adotada",
        "base_calculo_adotada",
        "base_calculo_adotada",
    ),
    (
        "valor_financiado",
        "valor_financiado",
        "valor_financiado",
    ),
    (
        "area_terreno_m2",
        "area_terreno_m2",
        "area_terreno_m2",
    ),
    (
        "testada_m",
        "testada_m",
        "testada_m",
    ),
    (
        "fracao_ideal",
        "fracao_ideal",
        "fracao_ideal",
    ),
    (
        "area_construida_m2",
        "area_construida_m2",
        "area_construida_m2",
    ),
    (
        "uso_iptu",
        "uso_iptu",
        "uso_iptu",
    ),
    (
        "padrao_iptu",
        "padrao_iptu",
        "padrao_iptu",
    ),
    (
        "acc_iptu",
        "acc_iptu",
        "acc_iptu",
    ),
    (
        "valor_extra_29",
        "acc_iptu_extra",
        "acc_iptu_extra",
    ),
]

expressoes_campos_com_falha = [
    falha_tipagem(
        coluna_bronze,
        coluna_silver,
        nome_falha,
    )
    for (
        coluna_bronze,
        coluna_silver,
        nome_falha,
    ) in mapeamento_tipagem
]

# COMMAND ----------

df_silver_com_falha = (
    df_silver
    .filter(
        F.col("s.quantidade_falhas_tipagem") > 0
    )
)

quantidade_falhas_silver = (
    df_silver_com_falha.count()
)

print(
    "Registros com falha informados pela Silver: "
    f"{quantidade_falhas_silver:,}"
)

# COMMAND ----------

condicao_join = (
    (
        F.col("b.arquivo_origem")
        == F.col("s.arquivo_origem")
    )
    & (
        F.col("b.aba_origem")
        == F.col("s.aba_origem")
    )
    & (
        F.col("b.numero_linha_origem")
        == F.col("s.numero_linha_origem")
    )
)

df_comparacao = (
    df_bronze
    .join(
        F.broadcast(df_silver_com_falha),
        on=condicao_join,
        how="inner",
    )
    .withColumn(
        "_campos_com_falha",
        F.filter(
            F.array(
                *expressoes_campos_com_falha
            ),
            lambda valor: valor.isNotNull(),
        ),
    )
    .withColumn(
        "_quantidade_falhas_detectadas",
        F.size(
            F.col("_campos_com_falha")
        ),
    )
)

# COMMAND ----------

df_comparacao = (
    df_comparacao
    .withColumn(
        "_status_qualidade",
        F.when(
            (
                F.col(
                    "s.quantidade_falhas_tipagem"
                ) >= 5
            )
            & (
                ~F.col(
                    "s.flag_data_transacao_valida"
                )
            )
            & (
                ~F.col(
                    "s.flag_cep_8_digitos"
                )
            ),
            F.lit("ESTRUTURA_DESLOCADA"),
        )
        .when(
            F.col(
                "s.quantidade_falhas_tipagem"
            ) == 1,
            F.lit("FALHA_TIPAGEM_ISOLADA"),
        )
        .otherwise(
            F.lit("REVISAR"),
        ),
    )
    .withColumn(
        "_elegivel_gold",
        F.col("_status_qualidade")
        != F.lit("ESTRUTURA_DESLOCADA"),
    )
)

# COMMAND ----------

df_excecoes = df_comparacao.select(
    F.col("s.id_registro").alias(
        "id_registro"
    ),
    F.col("s.arquivo_origem").alias(
        "arquivo_origem"
    ),
    F.col("s.aba_origem").alias(
        "aba_origem"
    ),
    F.col("s.numero_linha_origem").alias(
        "numero_linha_origem"
    ),
    F.col("s.ano_arquivo").alias(
        "ano_arquivo"
    ),
    F.col("s.numero_cadastro_sql").alias(
        "numero_cadastro_sql"
    ),

    F.col("_status_qualidade").alias(
        "status_qualidade"
    ),
    F.col("_elegivel_gold").alias(
        "elegivel_gold"
    ),
    F.col("_campos_com_falha").alias(
        "campos_com_falha"
    ),
    F.col(
        "_quantidade_falhas_detectadas"
    ).alias(
        "quantidade_falhas_detectadas"
    ),
    F.col(
        "s.quantidade_falhas_tipagem"
    ).alias(
        "quantidade_falhas_silver"
    ),

    # Valores brutos principais
    F.col("b.cep").alias("cep_bruto"),
    F.col(
        "b.natureza_transacao"
    ).alias(
        "natureza_transacao_bruta"
    ),
    F.col(
        "b.valor_transacao_declarado"
    ).alias(
        "valor_transacao_bruto"
    ),
    F.col(
        "b.data_transacao"
    ).alias(
        "data_transacao_bruta"
    ),
    F.col(
        "b.valor_venal_referencia"
    ).alias(
        "valor_venal_referencia_bruto"
    ),
    F.col(
        "b.proporcao_transmitida_percentual"
    ).alias(
        "proporcao_transmitida_bruta"
    ),
    F.col(
        "b.valor_venal_referencia_proporcional"
    ).alias(
        "valor_venal_proporcional_bruto"
    ),
    F.col(
        "b.base_calculo_adotada"
    ).alias(
        "base_calculo_bruta"
    ),
    F.col(
        "b.valor_financiado"
    ).alias(
        "valor_financiado_bruto"
    ),
    F.col(
        "b.area_terreno_m2"
    ).alias(
        "area_terreno_bruta"
    ),
    F.col("b.testada_m").alias(
        "testada_bruta"
    ),
    F.col("b.fracao_ideal").alias(
        "fracao_ideal_bruta"
    ),
    F.col(
        "b.area_construida_m2"
    ).alias(
        "area_construida_bruta"
    ),
    F.col("b.uso_iptu").alias(
        "uso_iptu_bruto"
    ),
    F.col("b.padrao_iptu").alias(
        "padrao_iptu_bruto"
    ),
    F.col("b.acc_iptu").alias(
        "acc_iptu_bruto"
    ),
    F.col("b.valor_extra_29").alias(
        "acc_iptu_extra_bruto"
    ),

    # Valores tipados principais
    F.col("s.cep").alias("cep_tipado"),
    F.col(
        "s.valor_transacao_declarado"
    ).alias(
        "valor_transacao_tipado"
    ),
    F.col(
        "s.data_transacao"
    ).alias(
        "data_transacao_tipada"
    ),
    F.col(
        "s.valor_venal_referencia"
    ).alias(
        "valor_venal_referencia_tipado"
    ),
    F.col(
        "s.base_calculo_adotada"
    ).alias(
        "base_calculo_tipada"
    ),
    F.col(
        "s.valor_financiado"
    ).alias(
        "valor_financiado_tipado"
    ),
    F.col(
        "s.area_terreno_m2"
    ).alias(
        "area_terreno_tipada"
    ),
    F.col(
        "s.area_construida_m2"
    ).alias(
        "area_construida_tipada"
    ),
    F.col("s.uso_iptu").alias(
        "uso_iptu_tipado"
    ),
    F.col("s.padrao_iptu").alias(
        "padrao_iptu_tipado"
    ),
    F.col("s.acc_iptu").alias(
        "acc_iptu_tipado"
    ),
    F.col("s.acc_iptu_extra").alias(
        "acc_iptu_extra_tipado"
    ),
)

# COMMAND ----------

quantidade_excecoes = df_excecoes.count()

print(
    f"Exceções identificadas: "
    f"{quantidade_excecoes:,}"
)

if quantidade_excecoes != quantidade_falhas_silver:
    raise ValueError(
        "A quantidade de exceções é diferente "
        "da quantidade informada pela Silver."
    )

divergencias_contagem = (
    df_excecoes
    .filter(
        F.col("quantidade_falhas_detectadas")
        != F.col("quantidade_falhas_silver")
    )
    .count()
)

if divergencias_contagem > 0:
    raise ValueError(
        "A identificação dos campos com falha "
        "não corresponde à contagem da Silver."
    )

print("Campos com falha validados.")

# COMMAND ----------

print("Resumo das exceções por classificação:")

display(
    df_excecoes
    .groupBy(
        "status_qualidade",
        "elegivel_gold",
    )
    .count()
    .orderBy("status_qualidade")
)

# COMMAND ----------

print("Falhas por campo:")

display(
    df_excecoes
    .select(
        F.explode(
            "campos_com_falha"
        ).alias("campo_com_falha")
    )
    .groupBy("campo_com_falha")
    .count()
    .orderBy(
        F.desc("count"),
        "campo_com_falha",
    )
)

# COMMAND ----------

print("Registros com falha isolada:")

display(
    df_excecoes
    .filter(
        F.col("status_qualidade")
        == "FALHA_TIPAGEM_ISOLADA"
    )
    .orderBy(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
    )
)

# COMMAND ----------

print("Registros com estrutura deslocada:")

display(
    df_excecoes
    .filter(
        F.col("status_qualidade")
        == "ESTRUTURA_DESLOCADA"
    )
    .orderBy(
        "arquivo_origem",
        "aba_origem",
        "numero_linha_origem",
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação das exceções

# COMMAND ----------

(
    df_excecoes.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_EXCECOES)
)

print(f"Tabela criada: {TABELA_EXCECOES}")

# COMMAND ----------

spark.sql(
    f"""
    CREATE OR REPLACE VIEW {VIEW_ELEGIVEIS_GOLD} AS

    SELECT
        silver.*

    FROM {TABELA_SILVER} AS silver

    LEFT ANTI JOIN {TABELA_EXCECOES} AS excecao
        ON silver.id_registro = excecao.id_registro
        AND excecao.status_qualidade
            = 'ESTRUTURA_DESLOCADA'
    """
)

print(f"View criada: {VIEW_ELEGIVEIS_GOLD}")

# COMMAND ----------

total_elegiveis_gold = spark.table(
    VIEW_ELEGIVEIS_GOLD
).count()

total_estrutura_deslocada = (
    spark.table(TABELA_EXCECOES)
    .filter(
        F.col("status_qualidade")
        == "ESTRUTURA_DESLOCADA"
    )
    .count()
)

print(f"Total da Silver: {total_silver:,}")
print(
    "Registros com estrutura deslocada: "
    f"{total_estrutura_deslocada:,}"
)
print(
    "Registros elegíveis para a Gold: "
    f"{total_elegiveis_gold:,}"
)

if (
    total_elegiveis_gold
    + total_estrutura_deslocada
    != total_silver
):
    raise ValueError(
        "A validação da quantidade elegível "
        "para a Gold falhou."
    )

print("Contagem de elegibilidade validada.")

# COMMAND ----------

print("Validação de qualidade da Silver concluída.")
print(f"Tabela de exceções: {TABELA_EXCECOES}")
print(f"View elegível para Gold: {VIEW_ELEGIVEIS_GOLD}")