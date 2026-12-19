# Databricks notebook source
# MAGIC %md
# MAGIC # 17 — Diagnóstico de cobertura ITBI × IPTU
# MAGIC Unidade de análise: uma transação da fato ITBI, identificada por hash.
# MAGIC Outros anos servem apenas para diagnóstico. Nenhum dado futuro é imputado.
# MAGIC A tabela de saída contém apenas indicadores agregados.

# COMMAND ----------

from pyspark.sql import functions as F

FATO = "workspace.gold.fato_itbi_transacoes"
DIM = "workspace.gold.dim_imovel_iptu"
SAIDA = "workspace.gold.diagnostico_cobertura_itbi_iptu"

def preenchido(nome):
    return F.coalesce(F.length(F.trim(F.col(nome))) > 0, F.lit(False))

def contar(condicao):
    return F.sum(F.when(condicao, 1).otherwise(0))

def percentual(n, d):
    return F.when(F.col(d) > 0, F.round(100.0 * F.col(n) / F.col(d), 4))

# COMMAND ----------

# O notebook 04 já normalizou os SQLs. Não completar nem truncar chaves inválidas.
fato = spark.table(FATO).select(
    "hash_conteudo",
    F.trim("numero_cadastro_sql").alias("sql_itbi"),
    F.col("ano_transacao").alias("ano"),
    preenchido("bairro").alias("tem_bairro")
)
dim = spark.table(DIM).select(
    "sql_normalizado", "ano_exercicio", "bairro_do_imovel",
    "cep_normalizado", "area_construida", "idade_imovel_anos",
    "tipo_de_uso_do_imovel", "tipo_de_padrao_da_construcao"
)

controle = fato.agg(
    F.count("*").alias("total"),
    F.countDistinct("hash_conteudo").alias("hashes"),
    contar(~F.col("tem_bairro")).alias("sem_bairro")
).first()

if not controle.total or controle.total != controle.hashes:
    raise ValueError("Fato vazia ou com hash nulo ou repetido. Revisar notebook 07.")

anos = sorted(r.ano_exercicio for r in dim.select("ano_exercicio").distinct().collect()
              if r.ano_exercicio is not None)
if not anos:
    raise ValueError("Dimensão sem exercícios disponíveis.")

print(f"Transações ITBI: {controle.total:,}")
print(f"Sem bairro na fato: {controle.sem_bairro:,}")
print(f"Exercícios IPTU: {anos}")

# COMMAND ----------

# Uma linha por SQL, com uma lista de exercícios e indicadores de disponibilidade.
# A agregação impede que vários exercícios multipliquem uma transação.
cadastros = (
    dim.groupBy("sql_normalizado")
    .agg(
        F.count("*").alias("n"),
        F.collect_set("ano_exercicio").alias("anos_iptu"),
        F.collect_list(F.struct(
            F.col("ano_exercicio").alias("ano_iptu"),
            preenchido("bairro_do_imovel").alias("bairro"),
            F.col("cep_normalizado").isNotNull().alias("cep"),
            (F.col("area_construida") > 0).alias("area"),
            F.col("idade_imovel_anos").isNotNull().alias("idade"),
            preenchido("tipo_de_uso_do_imovel").alias("uso"),
            preenchido("tipo_de_padrao_da_construcao").alias("padrao")
        )).alias("historico")
    )
)

problemas = cadastros.filter(
    F.col("sql_normalizado").isNull()
    | ~F.col("sql_normalizado").rlike(r"^[0-9]{11}$")
    | (F.col("n") != F.size("anos_iptu"))
).limit(1).count()

if problemas:
    raise ValueError("SQL inválido, exercício nulo ou chave repetida no IPTU. Revisar 16.")

# COMMAND ----------

base = (
    fato.join(cadastros, F.col("sql_itbi") == F.col("sql_normalizado"), "left")
    .withColumn("valido", F.coalesce(
        F.col("sql_itbi").rlike(r"^[0-9]{11}$"), F.lit(False)
    ))
    .withColumn("cad", F.expr(
        "try_element_at(filter(historico, x -> x.ano_iptu = ano), 1)"
    ))
    .withColumn("situacao",
        F.when(~F.col("valido"), "SQL_INVALIDO")
        .when(F.col("ano").isNull(), "SEM_ANO")
        .when(F.col("cad").isNotNull(), "MESMO_ANO")
        .when(F.col("sql_normalizado").isNull(), "SQL_NAO_ENCONTRADO")
        .when(F.expr("exists(anos_iptu, x -> x < ano)"), "COM_ANTERIOR")
        .otherwise("SOMENTE_POSTERIOR")
    )
)

# COM_ANTERIOR inclui casos com anos anteriores e posteriores, sem ano exato.
# A ausência de ano é classificada separadamente quando o SQL é válido.
categorias = [
    "SQL_INVALIDO", "SEM_ANO", "MESMO_ANO", "SQL_NAO_ENCONTRADO",
    "COM_ANTERIOR", "SOMENTE_POSTERIOR"
]
atributos = ["bairro", "cep", "area", "idade", "uso", "padrao"]

# COMMAND ----------

# Coletamos somente o resumo anual. As validações e a gravação usam o mesmo resultado.
agregado = base.groupBy("ano").agg(
    F.count("*").alias("total"),
    F.countDistinct("hash_conteudo").alias("hashes"),
    *[contar(F.col("situacao") == c).alias(c.lower()) for c in categorias],
    contar(~F.col("tem_bairro")).alias("sem_bairro_itbi"),
    contar(~F.col("tem_bairro") & F.col("cad.bairro")).alias("bairro_candidato"),
    *[contar(F.col("cad." + a)).alias("com_" + a) for a in atributos]
)
linhas = agregado.collect()
if sum(r.total for r in linhas) != controle.total:
    raise ValueError("O cruzamento alterou o total de transações.")
if sum(r.sem_bairro_itbi for r in linhas) != controle.sem_bairro:
    raise ValueError("Divergência na quantidade sem bairro.")
for r in linhas:
    if r.total != r.hashes or sum(r[c.lower()] for c in categorias) != r.total:
        raise ValueError(f"Falha de unicidade ou classificação em {r.ano}.")
    if r.bairro_candidato > min(r.sem_bairro_itbi, r.com_bairro):
        raise ValueError(f"Contagem de bairros inconsistente em {r.ano}.")

# COMMAND ----------

resumo = (
    spark.createDataFrame(linhas, agregado.schema)
    .withColumn("exercicio_disponivel", F.coalesce(F.col("ano").isin(anos), F.lit(False)))
    .withColumn("outros_anos", F.col("com_anterior") + F.col("somente_posterior"))
    .withColumn("sem_bairro_restante", F.col("sem_bairro_itbi") - F.col("bairro_candidato"))
    .withColumn("pct_cobertura", percentual("mesmo_ano", "total"))
    .withColumn("pct_bairro_candidato", percentual("bairro_candidato", "sem_bairro_itbi"))
    .withColumn("data_diagnostico", F.current_timestamp())
)

# Substitui apenas o diagnóstico agregado. Preserva a fato e a dimensão.
resumo.write.format("delta").mode("overwrite").saveAsTable(SAIDA)
gravado = spark.table(SAIDA)
if gravado.agg(F.sum("total")).first()[0] != controle.total:
    raise ValueError("Contagem gravada diverge da fato.")

display(gravado.orderBy("ano").select(
    "ano", "exercicio_disponivel", "total", "mesmo_ano", "pct_cobertura",
    "com_anterior", "somente_posterior", "sql_nao_encontrado", "sql_invalido",
    "sem_ano", "sem_bairro_itbi", "bairro_candidato", "sem_bairro_restante"
))
display(gravado.orderBy("ano").select(
    "ano", "mesmo_ano", *["com_" + a for a in atributos]
))

# COMMAND ----------

def soma(campo):
    return sum(r[campo] for r in linhas)

principal = [r for r in linhas if r.ano in anos]
total_periodo = sum(r.total for r in principal)
exatos = soma("mesmo_ano")
candidatos = soma("bairro_candidato")
print(f"Total da fato: {controle.total:,}")
print(f"Total em exercícios disponíveis: {total_periodo:,}")
for categoria in categorias:
    print(f"{categoria}: {soma(categoria.lower()):,}")
print(f"Cobertura no mesmo ano sobre toda a fato: {exatos / controle.total:.2%}")
if total_periodo:
    print(f"Cobertura nos exercícios disponíveis: {exatos / total_periodo:.2%}")
print(f"Sem bairro no ITBI: {controle.sem_bairro:,}")
print(f"Bairros candidatos no mesmo exercício: {candidatos:,}")
print(f"Sem bairro após preenchimento hipotético: {controle.sem_bairro - candidatos:,}")
print("Contagem e unicidade reconciliadas.")
print(f"Diagnóstico gravado em {SAIDA}")
