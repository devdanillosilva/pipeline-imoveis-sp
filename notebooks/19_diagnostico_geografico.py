# Databricks notebook source
# MAGIC %md
# MAGIC # 19 — Diagnóstico e enriquecimento geográfico
# MAGIC Preserva a fato 18. O bairro sugerido é uma estimativa para análise.
# MAGIC Referências do ITBI de 2019 até o ano anterior, sem preços nem dados futuros.
# MAGIC Reserva cerca de 20% dos imóveis para medir concordância fora da amostra.
# MAGIC Para validação do modelo, congelar as referências na data de corte do treino.

# COMMAND ----------

from pyspark.sql import functions as F, Window

FONTE = "workspace.gold.fato_itbi_enriquecida_iptu"
DESTINO = "workspace.gold.fato_itbi_enriquecida_geo"
DIAG = "workspace.gold.diagnostico_geografico"
INICIO, FIM = 2019, 2025
MIN_IMOVEIS = 5
MIN_DOMINANCIA = 0.90
METODOS = ["cep_rua", "cep", "setor_quadra"]
c = F.col

def contar(cond):
    return F.count(F.when(cond, 1))

def normalizar(nome):
    s = F.translate(F.upper(F.trim(c(nome))),
                    "ÁÀÂÃÄÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇ", "AAAAAEEEEIIIIOOOOOUUUUC")
    s = F.trim(F.regexp_replace(s, "[^A-Z0-9]+", " "))
    return F.when(F.length(s) > 0, s)

def pct(n, d):
    return f"{100*n/d:.2f}%" if d else "sem amostra"

# COMMAND ----------

fonte = spark.table(FONTE)
sql = F.trim(c("numero_cadastro_sql"))
cep = F.trim(c("cep"))
diverge = F.coalesce(c("flag_cep_divergente"), F.lit(False))
base = fonte.select(
    "hash_conteudo", "ano_transacao",
    F.when(sql.rlike(r"^[0-9]{11}$"), sql).alias("imovel"),
    (F.coalesce(F.length(F.trim(c("bairro_cadastral"))), F.lit(0)) == 0).alias("ausente"),
    normalizar("bairro").alias("rotulo"),
    normalizar("nome_logradouro").alias("rua"),
    normalizar("nome_de_logradouro_do_imovel_iptu").alias("rua_iptu"),
    F.when(cep.rlike(r"^[0-9]{8}$") & (cep != "00000000"), cep).alias("postal"),
    diverge.alias("diverge"),
    (diverge & (F.substring("cep", 1, 5) !=
                F.substring("cep_normalizado_iptu", 1, 5))).alias("prefixo_diferente"),
    F.coalesce(c("flag_cadastro_posterior_transacao"), F.lit(False)).alias("posterior")
).select(
    "*",
    F.substring("imovel", 1, 3).alias("setor"),
    F.substring("imovel", 4, 3).alias("quadra"),
    F.substring("imovel", 7, 4).alias("lote"),
    F.substring("imovel", 11, 1).alias("digito"),
    F.substring("imovel", 1, 6).alias("setor_quadra"),
    F.when(~c("diverge"), c("postal")).alias("cep"),
    (F.pmod(F.xxhash64("imovel"), F.lit(5)) == 0).alias("teste")
).withColumn("cep_rua", F.concat("cep", F.lit("|"), "rua"))

# COMMAND ----------

controle = base.agg(
    F.count("*").alias("total"),
    F.countDistinct("hash_conteudo").alias("hashes"),
    contar(c("ausente")).alias("sem_bairro"),
    contar(c("imovel").isNull()).alias("sql_invalido"),
    F.count("postal").alias("cep_formato"),
    F.countDistinct("postal").alias("ceps_distintos"),
    F.count("rua").alias("com_logradouro"),
    F.countDistinct("setor").alias("setores"),
    F.countDistinct("setor_quadra").alias("quadras"),
    contar(c("diverge")).alias("ceps_divergentes"),
    contar(c("prefixo_diferente")).alias("prefixos_diferentes"),
    contar(c("diverge") & (c("rua") == c("rua_iptu"))).alias("divergentes_mesma_rua"),
    contar(c("posterior")).alias("cadastro_posterior")
).first()
print(controle.asDict())
if not controle.total or controle.total != controle.hashes or controle.sql_invalido:
    raise ValueError("Revisar hashes e SQLs na fato enriquecida.")

display(base.groupBy("ano_transacao").agg(
    F.count("*").alias("total"), contar(c("ausente")).alias("sem_bairro"),
    contar(c("ausente") & c("cep").isNotNull()).alias("sem_bairro_com_cep_consistente"),
    contar(c("diverge")).alias("cep_divergente"),
    contar(c("prefixo_diferente")).alias("prefixo_divergente"),
    F.count("rua").alias("com_logradouro")
).orderBy("ano_transacao"))

# COMMAND ----------

# Limiares exploratórios. Não são probabilidades de acerto.
# Restrição adicional para os casos com CEP divergente ou cadastro posterior.
# Em 2019 não há treino anterior. Fora do período, apenas preservar a transação.
def preparar_geo(base):
    historico = (
        base.filter(c("ano_transacao").between(INICIO, FIM - 1)
                    & ~c("teste") & ~c("posterior") & ~c("diverge")
                    & c("rotulo").isNotNull()
                    & ~c("rotulo").isin("SEM BAIRRO", "NAO INFORMADO", "IGNORADO", "NULL"))
        .select("imovel", "rotulo", "ano_transacao", *METODOS)
        .withColumn("ano_alvo", F.explode(F.sequence(
            c("ano_transacao").cast("int") + 1, F.lit(FIM))))
    )

    def abrir(df):
        pares = [x for m in METODOS for x in (F.lit(m), c(m))]
        return (df.select("*", F.explode(F.create_map(*pares)).alias("metodo", "chave"))
                .filter(c("chave").isNotNull()))

    # Um voto por imóvel em cada chave. Ignorar imóveis com rótulos conflitantes.
    k = ["ano_alvo", "metodo", "chave"]
    votos = (
        abrir(historico).groupBy(*k, "imovel")
        .agg(F.min("rotulo").alias("nome"), F.max("rotulo").alias("ultimo"))
        .filter(c("nome") == c("ultimo"))
        .groupBy(*k, "nome").count()
    )
    w = Window.partitionBy(*k)
    mapa = (
        votos.withColumn("apoio", F.sum("count").over(w))
        .withColumn("n_bairros", F.count("*").over(w))
        .withColumn("ordem", F.row_number().over(w.orderBy(F.desc("count"), "nome")))
        .filter(c("ordem") == 1)
        .withColumn("dominancia", c("count") / c("apoio"))
        .filter((c("apoio") >= MIN_IMOVEIS) & (c("dominancia") >= MIN_DOMINANCIA))
        .select(*k, F.struct("nome", "apoio", "dominancia", "n_bairros").alias("info"))
    )
    alvos = base.filter(
        c("ano_transacao").between(INICIO + 1, FIM)
        & ~c("posterior") & ~c("diverge")
        & (c("ausente") | (c("teste") & c("rotulo").isNotNull()))
    ).withColumn("ano_alvo", c("ano_transacao"))

    sugestoes = (
        abrir(alvos).join(mapa, k, "inner").groupBy("hash_conteudo")
        .agg(*[F.first(F.when(c("metodo") == m, c("info")), ignorenulls=True)
               .alias("ref_" + m) for m in METODOS])
    )
    refs = [c("ref_" + m) for m in METODOS]
    nomes = F.array_distinct(F.filter(F.array(*[r["nome"] for r in refs]),
                                      lambda x: x.isNotNull()))
    return (
        base.join(sugestoes, "hash_conteudo", "left")
        .withColumn("conflito", F.size(nomes) > 1)
        .withColumn("escolha", F.when(~c("conflito"), F.coalesce(*refs)))
        .withColumn("metodo_geo", F.when(c("escolha").isNotNull(),
            F.coalesce(*[F.when(c("ref_" + m).isNotNull(), F.lit(m)) for m in METODOS])))
    )

geo = preparar_geo(base)

# COMMAND ----------

# As sugestões para imóveis de teste ficam disponíveis somente para avaliação.
extras = geo.select(
    "hash_conteudo", "setor", "quadra", "lote", "digito", "setor_quadra",
    F.when(c("ausente"), c("escolha.nome")).alias("bairro_sugerido_geo"),
    F.when(c("ausente"), c("metodo_geo")).alias("metodo_bairro_geo"),
    F.when(c("ausente"), c("escolha.apoio")).alias("apoio_imoveis_geo"),
    F.when(c("ausente"), c("escolha.dominancia")).alias("dominancia_geo"),
    (c("ausente") & c("conflito")).alias("flag_conflito_geo"),
    (c("teste") & c("rotulo").isNotNull() & ~c("ausente") &
     c("ano_transacao").between(INICIO + 1, FIM)).alias("flag_teste_geo"),
    *[c("ref_" + m + ".nome").alias("_prev_" + m) for m in METODOS],
    c("escolha.nome").alias("_prev_conjunto"), c("rotulo").alias("_real"),
    c("ausente").alias("_ausente")
)

# COMMAND ----------

# Materializar somente o resultado intermediário compacto para evitar recalcular
# as janelas em cada ação. O nome exclusivo evita colisões entre execuções.
from uuid import uuid4
TEMP = "workspace.gold.tmp_geo_" + uuid4().hex
print(f"Tabela temporária desta execução: {TEMP}")

def diagnosticar(d):
    teste = c("flag_teste_geo")
    medidas = [F.count("*").alias("total"), contar(c("_ausente")).alias("sem_bairro_antes"),
               contar(teste).alias("teste"), contar(c("flag_conflito_geo")).alias("conflitos")]
    for m in METODOS + ["conjunto"]:
        prev = c("_prev_" + m)
        medidas.extend([
            contar(teste & prev.isNotNull()).alias(m + "_avaliados"),
            contar(teste & (prev == c("_real"))).alias(m + "_acertos"),
            contar(c("_ausente") & prev.isNotNull()).alias(m + "_candidatos")
        ])
    return d.groupBy("ano_transacao").agg(*medidas)

def validar(df):
    original = F.coalesce(F.length(F.trim("bairro_cadastral")), F.lit(0)) > 0
    r = df.agg(
        F.count("*").alias("total"), F.countDistinct("hash_conteudo").alias("hashes"),
        contar(original & ~c("bairro_geo").eqNullSafe(c("bairro_cadastral"))).alias("alterados"),
        contar(c("bairro_sugerido_geo").isNotNull()).alias("recuperados"),
        contar(c("bairro_geo").isNull()).alias("restantes")
    ).first()
    if (r.total != controle.total or r.hashes != r.total or r.alterados
            or r.recuperados + r.restantes != controle.sem_bairro):
        raise ValueError(f"Falha de reconciliação: {r.asDict()}")
    return r

# COMMAND ----------

extras.write.format("delta").mode("errorifexists").saveAsTable(TEMP)
try:
    aux = spark.table(TEMP)
    dados = fonte.join(aux, "hash_conteudo", "left")
    anual = diagnosticar(dados)
    linhas = anual.collect()
    if sum(r.total for r in linhas) != controle.total:
        raise ValueError("A junção modificou o total de transações.")
    saida = (
        dados.withColumn("bairro_geo", F.when(c("_ausente"), c("bairro_sugerido_geo"))
                         .otherwise(c("bairro_cadastral")))
        .withColumn("origem_bairro_geo",
                    F.when(~c("_ausente"), c("origem_bairro"))
                    .when(c("bairro_sugerido_geo").isNotNull(), F.lit("INFERIDO"))
                    .otherwise("AUSENTE"))
        .withColumn("data_carga_geo", F.current_timestamp())
        .drop("_real", "_ausente", *["_prev_" + m for m in METODOS + ["conjunto"]])
    )
    antes = validar(saida)
    saida.write.format("delta").mode("overwrite").saveAsTable(DESTINO)
    depois = validar(spark.table(DESTINO))
    if antes != depois:
        raise ValueError("A gravação alterou o resumo.")
    spark.createDataFrame(linhas, anual.schema).write.format("delta").mode("overwrite").saveAsTable(DIAG)
finally:
    spark.sql(f"DROP TABLE IF EXISTS {TEMP}")

# COMMAND ----------

display(spark.table(DIAG).orderBy("ano_transacao"))
def soma(nome):
    return sum(r[nome] for r in linhas)

print("DIAGNÓSTICO E ENRIQUECIMENTO GEOGRÁFICO")
print(f"Transações: {depois.total:,}")
print(f"Sem bairro antes: {controle.sem_bairro:,}")
print(f"Teste com bairro conhecido: {soma('teste'):,}")
for m in METODOS + ["conjunto"]:
    n = soma(m + "_avaliados")
    a = soma(m + "_acertos")
    print(f"{m} | candidatos: {soma(m + '_candidatos'):,} | avaliados: {n:,} | "
          f"concordância: {pct(a,n)} | cobertura do teste: {pct(n,soma('teste'))}")
print(f"Conflitos sem preenchimento: {soma('conflitos'):,}")
print(f"Bairros inferidos: {depois.recuperados:,}")
print(f"Sem bairro após: {depois.restantes:,}")
print(f"Cobertura final: {pct(depois.total - depois.restantes, depois.total)}")
print(f"Fato geográfica: {DESTINO}")
print(f"Diagnóstico: {DIAG}")
