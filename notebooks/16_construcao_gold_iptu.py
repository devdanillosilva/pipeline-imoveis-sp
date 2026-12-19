# Databricks notebook source
# MAGIC %md
# MAGIC # 16 — Cadastro histórico de imóveis do IPTU
# MAGIC Uma linha por SQL e exercício. Executar após a validação do notebook 14.
# MAGIC A carga completa substitui somente a dimensão Gold após as verificações.

# COMMAND ----------

from pyspark.sql import functions as F

ORIGEM = "workspace.silver.vw_iptu_cadastro_elegivel_gold"
VALIDACAO = "workspace.silver.validacao_qualidade_iptu"
DESTINO = "workspace.gold.dim_imovel_iptu"
ANOS = set(range(2019, 2026))

controles = {
    r.indicador: int(r.valor)
    for r in spark.table(VALIDACAO).select("indicador", "valor").collect()
}
esperado = controles["total_elegiveis_gold"]
if esperado <= 0 or esperado + controles["total_excecoes"] != controles["total_silver"]:
    raise ValueError("Revise a reconciliação do notebook 14.")

origem = spark.table(ORIGEM)
print(f"Origem: {ORIGEM}")
print(f"Destino: {DESTINO}")
print(f"Esperado pelo notebook 14: {esperado:,}")

# COMMAND ----------

# Preserva os campos da Silver, inclusive endereço, valores cadastrais e origem.
# O SQL permanece textual para preservar zeros à esquerda.
exercicio = F.col("ano_do_exercicio")
construcao = F.col("ano_da_construcao_corrigido")
cep = F.trim(F.col("cep_do_imovel"))

dim = (
    origem
    .withColumn("sql_normalizado", F.regexp_replace(
        F.trim(F.col("numero_do_contribuinte")), "-", ""
    ))
    .withColumn("ano_exercicio", F.when(
        exercicio.isin(sorted(ANOS)), exercicio.cast("int")
    ))
    .withColumn("cep_normalizado", F.when(
        cep.rlike(r"^[0-9]{5}-?[0-9]{3}$"), F.regexp_replace(cep, "-", "")
    ))
    .withColumn("idade_imovel_anos", F.when(
        (construcao > 0) & (construcao <= exercicio)
        & (construcao == F.floor(construcao)),
        (exercicio - construcao).cast("int")
    ))
    .withColumn("data_carga_gold", F.current_timestamp())
)

# COMMAND ----------

def validar(df, etapa):
    # Uma única agregação por chave identifica repetições sem deduplicar.
    chaves = (
        df.groupBy("ano_exercicio", "sql_normalizado")
        .agg(
            F.count("*").alias("n"),
            F.sum(F.when(
                F.col("ano_arquivo").eqNullSafe(F.col("ano_exercicio")),
                0
            ).otherwise(1)).alias("divergencias")
        )
    )
    invalido = (
        F.col("sql_normalizado").isNull()
        | ~F.col("sql_normalizado").rlike(r"^[0-9]{11}$")
    )
    linhas = (
        chaves.groupBy("ano_exercicio")
        .agg(
            F.sum("n").alias("total"),
            F.sum("divergencias").alias("divergencias"),
            F.sum(F.when(invalido, 1).otherwise(0)).alias("invalidos"),
            F.sum(F.col("n") - 1).alias("excedentes")
        )
        .orderBy("ano_exercicio").collect()
    )
    totais = {}
    for r in linhas:
        print(f"{etapa} | {r.ano_exercicio} | {r.total:,} registros")
        if r.divergencias or r.invalidos or r.excedentes:
            raise ValueError(f"{etapa} com chaves inconsistentes: {r.asDict()}")
        totais[r.ano_exercicio] = r.total
    if set(totais) != ANOS or sum(totais.values()) != esperado:
        raise ValueError(f"{etapa} com anos ou contagem divergentes: {totais}")
    return totais

antes = validar(dim, "Pré-gravação")

# COMMAND ----------

# Carga integral do histórico de 2019 a 2025. Impede apagar anos adicionais.
if spark.catalog.tableExists(DESTINO):
    anos_atuais = {
        r.ano_exercicio for r in
        spark.table(DESTINO).select("ano_exercicio").distinct().collect()
    }
    if anos_atuais - ANOS:
        raise ValueError(f"Destino contém anos fora da carga: {anos_atuais - ANOS}")

(
    dim.write.format("delta")
    .mode("overwrite")
    .saveAsTable(DESTINO)
)

# COMMAND ----------

gold = spark.table(DESTINO)
depois = validar(gold, "Gold")
if antes != depois:
    raise ValueError("Contagens anuais divergentes após a gravação.")

display(
    gold.groupBy("ano_exercicio")
    .agg(
        F.count("*").alias("imoveis"),
        F.count("idade_imovel_anos").alias("com_idade"),
        F.count("cep_normalizado").alias("com_cep_formatado"),
        F.sum(F.when(F.col("bairro_preenchido"), 1).otherwise(0)).alias("com_bairro")
    ).orderBy("ano_exercicio")
)

print(f"Total elegível da Silver: {esperado:,}")
print(f"Total na dimensão Gold: {sum(depois.values()):,}")
print("Chaves SQL + exercício duplicadas: 0")
print("Reconciliação anual concluída.")
print(f"Tabela: {DESTINO}")
