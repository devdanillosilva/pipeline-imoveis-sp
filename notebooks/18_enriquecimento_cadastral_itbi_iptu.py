# Databricks notebook source
# MAGIC %md
# MAGIC # 18 — Enriquecimento cadastral ITBI × IPTU
# MAGIC Uma linha por hash da fato. Prioriza o exercício da transação e depois
# MAGIC o anterior mais recente. Anos posteriores servem apenas ao diagnóstico.
# MAGIC A data de cadastramento não comprova a disponibilidade pública do arquivo.
# MAGIC Excluir indicadores de cobertura futura das variáveis do modelo.

# COMMAND ----------

from pyspark.sql import functions as F

FATO = "workspace.gold.fato_itbi_transacoes"
DIM = "workspace.gold.dim_imovel_iptu"
DIAG = "workspace.gold.diagnostico_cobertura_itbi_iptu"
DESTINO = "workspace.gold.fato_itbi_enriquecida_iptu"
CATEGORIAS = [
    "MESMO_ANO", "COM_ANTERIOR", "SOMENTE_POSTERIOR",
    "SQL_NAO_ENCONTRADO", "SQL_INVALIDO", "SEM_ANO"
]

fato = spark.table(FATO)
dim = spark.table(DIM)
referencia = spark.table(DIAG).collect()
esperado = {r.ano: r.asDict() for r in referencia}
if not esperado or len(esperado) != len(referencia):
    raise ValueError("Diagnóstico anual vazio ou repetido. Revisar notebook 17.")

controle = fato.agg(
    F.count("*").alias("total"),
    F.countDistinct("hash_conteudo").alias("unicos")
).first()
if not controle.total or controle.total != controle.unicos:
    raise ValueError("Fato vazia ou hash nulo ou duplicado.")
if controle.total != sum(r.total for r in referencia):
    raise ValueError("Fato diferente do diagnóstico. Atualize o notebook 17.")

# COMMAND ----------

def texto(c):
    return F.when(F.length(F.trim(c)) > 0, F.trim(c))

def cep(c):
    valor = F.trim(c)
    return F.when(valor.rlike(r"^[0-9]{5}-?[0-9]{3}$"), F.regexp_replace(valor, "-", ""))

def contar(condicao):
    return F.sum(F.when(condicao, 1).otherwise(0))

def origem(a, b):
    return (F.when(a.isNotNull(), "ITBI")
            .when(b.isNotNull() & F.col("flag_cadastro_anterior"), "IPTU_ANTERIOR")
            .when(b.isNotNull(), "IPTU_MESMO_ANO")
            .otherwise("AUSENTE"))

# COMMAND ----------

# Primeiro escolher apenas o ano. Assim o histórico não multiplica transações.
def enriquecer(fato, dim):
    anos = dim.groupBy("sql_normalizado").agg(
        F.collect_set("ano_exercicio").alias("_anos")
    ).withColumnRenamed("sql_normalizado", "_sql")
    base = (
        fato.withColumn("_sql", F.trim("numero_cadastro_sql"))
        .join(anos, "_sql", "left")
        .withColumn("_escolhido", F.when(
            F.col("_sql").rlike(r"^[0-9]{11}$"),
            F.expr("array_max(filter(_anos, x -> x <= ano_transacao))")
        ))
        .withColumn("tipo_correspondencia_iptu",
            F.when(~F.coalesce(F.col("_sql").rlike(r"^[0-9]{11}$"), F.lit(False)), "SQL_INVALIDO")
            .when(F.col("ano_transacao").isNull(), "SEM_ANO")
            .when(F.col("_escolhido") == F.col("ano_transacao"), "MESMO_ANO")
            .when(F.col("_escolhido").isNotNull(), "COM_ANTERIOR")
            .when(F.col("_anos").isNull(), "SQL_NAO_ENCONTRADO")
            .otherwise("SOMENTE_POSTERIOR"))
    )

    # Preservar todos os campos originais do ITBI e separar os do IPTU pelo sufixo.
    cad = dim.select(*[F.col(c).alias(c + "_iptu") for c in dim.columns])
    df = base.join(
        cad,
        (F.col("_sql") == F.col("sql_normalizado_iptu"))
        & (F.col("_escolhido") == F.col("ano_exercicio_iptu")),
        "left"
    ).drop("_anos", "_escolhido", "_sql")

    ano = F.col("ano_exercicio_iptu")
    diferenca = F.col("ano_transacao") - ano
    bairro_a = texto(F.col("bairro"))
    bairro_b = texto(F.col("bairro_do_imovel_iptu"))
    cep_a = cep(F.col("cep"))
    cep_b = cep(F.col("cep_normalizado_iptu"))
    return (
        df.withColumn("flag_enriquecido_iptu", ano.isNotNull())
        .withColumn("defasagem_cadastral_anos", diferenca)
        .withColumn("flag_cadastro_mesmo_ano", F.coalesce(diferenca == 0, F.lit(False)))
        .withColumn("flag_cadastro_anterior", F.coalesce(diferenca > 0, F.lit(False)))
        .withColumn("flag_cadastro_posterior_transacao",
                    F.col("data_do_cadastramento_iptu") > F.col("data_transacao"))
        .withColumn("idade_estimada_na_transacao",
                    F.col("idade_imovel_anos_iptu") + diferenca)
        .withColumn("bairro_cadastral", F.coalesce(bairro_a, bairro_b))
        .withColumn("origem_bairro", origem(bairro_a, bairro_b))
        .withColumn("cep_cadastral", F.coalesce(cep_a, cep_b))
        .withColumn("origem_cep", origem(cep_a, cep_b))
        .withColumn("flag_cep_divergente", cep_a != cep_b)
        .withColumn("data_enriquecimento", F.current_timestamp())
    )

# COMMAND ----------

def validar(df):
    tipo = F.col("tipo_correspondencia_iptu")
    falha = (
        (F.col("flag_cadastro_mesmo_ano") != (tipo == "MESMO_ANO"))
        | (F.col("flag_cadastro_anterior") != (tipo == "COM_ANTERIOR"))
        | (F.col("flag_enriquecido_iptu") != tipo.isin("MESMO_ANO", "COM_ANTERIOR"))
        | (F.col("defasagem_cadastral_anos") < 0)
    )
    resumo = df.groupBy("ano_transacao").agg(
        F.count("*").alias("total"),
        F.countDistinct("hash_conteudo").alias("unicos"),
        contar(falha).alias("falhas"),
        *[contar(tipo == c).alias(c.lower()) for c in CATEGORIAS],
        contar(F.col("origem_bairro") == "IPTU_MESMO_ANO").alias("bairro_candidato"),
        contar(F.col("origem_bairro") == "IPTU_ANTERIOR").alias("bairro_anterior"),
        contar(F.col("origem_bairro") == "AUSENTE").alias("sem_bairro"),
        contar(F.col("flag_cadastro_posterior_transacao")).alias("cadastro_posterior"),
        contar(F.col("flag_cep_divergente")).alias("cep_divergente")
    ).collect()
    if {r.ano_transacao for r in resumo} != set(esperado):
        raise ValueError("Anos incompatíveis com o diagnóstico.")
    for r in resumo:
        if r.total != r.unicos or r.falhas:
            raise ValueError(f"Duplicidade ou associação temporal incorreta: {r}")
        for k in ["total", "bairro_candidato"] + [c.lower() for c in CATEGORIAS]:
            if r[k] != esperado[r.ano_transacao][k]:
                raise ValueError(f"Divergência com notebook 17 em {r.ano_transacao}, campo {k}")
    return resumo

resultado = enriquecer(fato, dim)
antes = validar(resultado)
print("Contagens anuais, categorias e unicidade validadas antes da gravação.")

# COMMAND ----------

# Carga completa. Substitui somente a tabela enriquecida.
resultado.write.format("delta").mode("overwrite").saveAsTable(DESTINO)
gravado = spark.table(DESTINO)
depois = validar(gravado)
if {r.ano_transacao: r for r in antes} != {r.ano_transacao: r for r in depois}:
    raise ValueError("O resumo mudou durante a gravação.")

# COMMAND ----------

display(gravado.groupBy("ano_transacao", "tipo_correspondencia_iptu",
                        "defasagem_cadastral_anos").count()
        .orderBy("ano_transacao", "tipo_correspondencia_iptu", "defasagem_cadastral_anos"))
display(gravado.groupBy("origem_bairro", "origem_cep").count().orderBy(F.desc("count")))

def soma(nome):
    return sum(r[nome] for r in depois)

print(f"Total da fato: {controle.total:,}")
print(f"Total gravado: {soma('total'):,}")
for c in CATEGORIAS:
    print(f"{c}: {soma(c.lower()):,}")
print(f"Enriquecidas: {soma('mesmo_ano') + soma('com_anterior'):,}")
print(f"Bairros candidatos do mesmo ano: {soma('bairro_candidato'):,}")
print(f"Bairros candidatos de anos anteriores: {soma('bairro_anterior'):,}")
print(f"Sem bairro cadastral: {soma('sem_bairro'):,}")
print(f"CEPs divergentes: {soma('cep_divergente'):,}")
print(f"Data de cadastramento posterior à transação: {soma('cadastro_posterior'):,}")
print(f"Reconciliação concluída. Tabela: {DESTINO}")
