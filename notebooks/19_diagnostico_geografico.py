# Databricks notebook source
# MAGIC %md
# MAGIC # 19 — Diagnóstico geográfico do ITBI enriquecido
# MAGIC Análise retrospectiva. Nenhum bairro é alterado.
# MAGIC A validação separa imóveis por SQL, mantendo todas as vendas do mesmo
# MAGIC imóvel no mesmo grupo. Para modelagem, refazer os mapas em cada janela temporal.

# COMMAND ----------

from pyspark.sql import functions as F, Window

FONTE = "workspace.gold.fato_itbi_enriquecida_iptu"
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
cep = F.trim(c("cep_cadastral"))
diverge = F.coalesce(c("flag_cep_divergente"), F.lit(False))
base = fonte.select(
    "hash_conteudo", "ano_transacao",
    F.when(sql.rlike(r"^[0-9]{11}$"), sql).alias("imovel"),
    (F.coalesce(F.length(F.trim(c("bairro_cadastral"))), F.lit(0)) == 0).alias("ausente"),
    normalizar("bairro_cadastral").alias("rotulo"),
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

# Cada imóvel dá no máximo um voto por método e chave.
# Se houver rótulos conflitantes para o mesmo imóvel nessa chave, ele não vota.
longo = base.select(
    "hash_conteudo", "imovel", "rotulo", "ausente", "teste", "posterior",
    F.explode(F.create_map(*[
        item for nome in METODOS for item in (F.lit(nome), c(nome))
    ])).alias("metodo", "chave")
)
chaves = ["metodo", "chave"]
votos = (
    longo.filter(~c("teste") & ~c("posterior") & c("chave").isNotNull()
                 & c("rotulo").isNotNull())
    .groupBy(*chaves, "imovel")
    .agg(F.min("rotulo").alias("bairro_min"), F.max("rotulo").alias("bairro_max"))
    .filter(c("bairro_min") == c("bairro_max"))
    .groupBy(*chaves, "bairro_min").count()
)
janela = Window.partitionBy(*chaves)
mapa = (
    votos.withColumn("apoio", F.sum("count").over(janela))
    .withColumn("bairros", F.count("*").over(janela))
    .withColumn("ordem", F.row_number().over(
        janela.orderBy(F.desc("count"), "bairro_min")))
    .filter(c("ordem") == 1)
    .withColumn("dominancia", c("count") / c("apoio"))
    .withColumn("sugestao", F.when(
        (c("apoio") >= MIN_IMOVEIS) & (c("dominancia") >= MIN_DOMINANCIA),
        c("bairro_min")))
)

# COMMAND ----------

# Perfil das chaves observadas no treino. Uma linha por método e chave.
display(mapa.groupBy("metodo").agg(
    F.count("*").alias("chaves"),
    contar(c("bairros") == 1).alias("bairro_unico"),
    contar(c("bairros") > 1).alias("varios_bairros"),
    F.max("bairros").alias("max_bairros"),
    F.count("sugestao").alias("chaves_aprovadas")
).orderBy("metodo"))

# COMMAND ----------

# Aplicar o mesmo mapa ao teste e aos ausentes. Não usar cadastros posteriores.
# O potencial estimado usa apenas os votos de treino, sem reajuste na base inteira.
avaliar = (
    longo.filter(c("ausente") | (c("teste") & c("rotulo").isNotNull() & ~c("posterior")))
    .join(mapa.select(*chaves, "sugestao"), chaves, "left")
    .groupBy("hash_conteudo", "rotulo", "ausente", "posterior")
    .agg(*[F.max(F.when(c("metodo") == nome, c("sugestao"))).alias(nome)
           for nome in METODOS])
)
# Quando métodos aprovados discordam, a regra conjunta se abstém.
opcoes = F.array_distinct(F.filter(F.array(*METODOS), lambda x: x.isNotNull()))
avaliar = avaliar.withColumn("opcoes", opcoes).withColumn(
    "conjunto", F.when(F.size("opcoes") == 1, F.get("opcoes", 0))
)
metricas = [
    contar(c("ausente")).alias("ausentes"),
    contar(~c("ausente")).alias("teste"),
    contar(c("ausente") & ~c("posterior") & (F.size("opcoes") > 1)).alias("conflitos")
]
for nome in METODOS + ["conjunto"]:
    candidato = c(nome).isNotNull() & ~c("posterior")
    metricas.extend([
        contar(candidato & c("ausente")).alias(nome + "_potencial"),
        contar(candidato & ~c("ausente")).alias(nome + "_testados"),
        contar(candidato & ~c("ausente") & (c(nome) == c("rotulo"))).alias(nome + "_acertos")
    ])

resultado = avaliar.agg(*metricas).first().asDict()
if resultado["ausentes"] != controle.sem_bairro:
    raise ValueError("O total de bairros ausentes mudou durante a análise.")
if not resultado["teste"]:
    raise ValueError("Sem amostra de teste para avaliar os métodos.")

# COMMAND ----------

print("DIAGNÓSTICO GEOGRÁFICO")
print(f"Transações: {controle.total:,}")
print(f"Sem bairro cadastral: {controle.sem_bairro:,}")
print(f"Teste com bairro conhecido: {resultado['teste']:,}")
print(f"Limiares exploratórios: {MIN_IMOVEIS} imóveis e {MIN_DOMINANCIA:.0%} de dominância")
for nome in METODOS + ["conjunto"]:
    n = resultado[nome + "_testados"]
    a = resultado[nome + "_acertos"]
    p = resultado[nome + "_potencial"]
    print(f"{nome} | candidatos: {p:,} | teste: {n:,} | acertos: {a:,} | "
          f"concordância: {pct(a,n)} | cobertura do teste: {pct(n,resultado['teste'])}")
print(f"Ausentes com sugestões conflitantes: {resultado['conflitos']:,}")
print(f"Sem sugestão conjunta: {controle.sem_bairro - resultado['conjunto_potencial']:,}")
print("Análise concluída. Nenhuma tabela foi modificada.")
