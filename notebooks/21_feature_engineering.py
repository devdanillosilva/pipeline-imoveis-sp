# Databricks notebook source
# MAGIC %md
# MAGIC # 21 — Preparação dos apartamentos para modelagem
# MAGIC Uma linha por transação elegível. Ajuste em 2019–2023, validação em 2024
# MAGIC e teste em 2025. Não ler preços de teste para decidir transformações.
# MAGIC Os nomes permitidos para o modelo ficam na tabela de parâmetros.
# MAGIC Valores monetários nominais. A área é construída, não necessariamente privativa.

# COMMAND ----------

from pyspark.sql import functions as F
from functools import reduce
from math import pi, isfinite
from uuid import uuid4

FONTE = "workspace.gold.base_analitica_imoveis"
DESTINO = "workspace.gold.features_apartamentos"
PARAM = "workspace.gold.parametros_features_apartamentos"
VOCAB = "workspace.gold.categorias_features_apartamentos"
EXECUCAO = uuid4().hex
MIN_FREQ = 20
C = F.col
CHAVE = "hash_conteudo"
DIVISAO = "particao_temporal"
ALVO = "preco_venda"

# Usar a lista explícita no notebook 22. Nenhuma chave ou estatística do alvo entra em X.
NUMERICAS = ["area_m2", "log_area", "idade_anos", "idade_ausente",
             "meses_desde_2019", "mes_seno", "mes_cosseno"]
CATEGORICAS = ["padrao", "cep5", "setor_fiscal", "setor_quadra_fiscal", "bairro_itbi"]
# Usar representação esparsa para one-hot no modelo linear ou suporte nativo no boosting.
# Não transformar CEP, setor ou quadra em grandezas numéricas.
print(f"Execução: {EXECUCAO}")

# COMMAND ----------

def volumes(df):
    return {r[DIVISAO]: r["count"] for r in df.groupBy(DIVISAO).count().collect()}

def contar(cond):
    return F.count(F.when(cond, 1))

def normalizar(col):
    texto = F.translate(F.upper(F.trim(C(col))),
                        "ÁÀÂÃÄÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇ", "AAAAAEEEEIIIIOOOOOUUUUC")
    texto = F.trim(F.regexp_replace(texto, "[^A-Z0-9]+", " "))
    return F.when(~texto.isin("", "NULL", "NONE", "NAN", "IGNORADO",
                              "SEM BAIRRO", "NAO INFORMADO"), texto)

def codigo(col, n):
    x = F.trim(C(col))
    return F.when(x.rlike("^[0-9]{" + str(n) + "}$") & (x != "0"*n), x)

def finito(x):
    return x.isNotNull() & ~F.isnan(x) & (F.abs(x) < F.lit(float("inf")))

# COMMAND ----------

origem = spark.table(FONTE).filter(C("elegivel_modelo"))
ano = F.year("data_transacao")
particao = (F.when(ano.between(2019, 2023), "TREINO")
            .when(ano == 2024, "VALIDACAO").when(ano == 2025, "TESTE"))
esperado = volumes(origem)
if set(esperado) != {"TREINO", "VALIDACAO", "TESTE"}:
    raise ValueError(f"Divisão temporal inesperada: {esperado}")

erros = origem.filter(
    ~C(DIVISAO).eqNullSafe(particao)
    | ~C("ano_transacao").eqNullSafe(ano)
    | ~finito(C("area_m2")) | (C("area_m2") <= 0)
    | ~finito(C(ALVO)) | (C(ALVO) <= 0)
).limit(1).count()
if erros:
    raise ValueError("Revise datas, partições, áreas ou valores no notebook 20.")

# Usar bairro original. O mapa do notebook 19 para 2025 pode incorporar 2024.
# Idade cadastral disponível somente sob as restrições do notebook 20.
idade = C("idade_eda").cast("double")
base = origem.select(
    CHAVE, DIVISAO, "data_transacao", ALVO, "area_m2",
    F.when(finito(idade) & (idade >= 0)
           & (C("ano_exercicio_iptu") <= ano)
           & ~C("flag_cadastro_posterior_transacao"), idade).alias("_idade"),
    normalizar("descricao_padrao_iptu").alias("padrao"),
    codigo("cep5_itbi", 5).alias("cep5"),
    codigo("setor", 3).alias("setor_fiscal"),
    codigo("setor_quadra", 6).alias("setor_quadra_fiscal"),
    normalizar("bairro").alias("bairro_itbi")
)
treino = base.filter(C(DIVISAO) == "TREINO")
print("Volumes de origem", esperado)

# COMMAND ----------

# P1/P99 apenas para auditoria. Sem remoção ou truncamento de preços e áreas.
q = [0.01, 0.50, 0.99]
stats = treino.agg(*[
    F.percentile_approx(v, q, 10000).alias(v) for v in ("area_m2", "_idade", ALVO)
]).first().asDict()
if stats["_idade"] is None:
    raise ValueError("Idade ausente em todo o treino. Revisar fonte antes de imputar.")
area_lo, area_med, area_hi = map(float, stats["area_m2"])
idade_lo, mediana, idade_hi = map(float, stats["_idade"])
preco_lo, preco_med, preco_hi = map(float, stats[ALVO])
if not all(isfinite(v) for v in (area_lo, area_hi, mediana, preco_lo, preco_hi)):
    raise ValueError("Percentis inválidos.")
print("P1, P50 e P99 no treino", stats)
print("Preços extremos no treino (somente diagnóstico):",
      treino.filter(~C(ALVO).between(preco_lo, preco_hi)).count())

# COMMAND ----------

# Vocabulário ajustado sem usar o preço. Cada chave tem uma linha por categoria.
def longo(df):
    pares = [x for nome in CATEGORICAS for x in (F.lit(nome), C(nome))]
    return df.select(CHAVE, F.explode(F.create_map(*pares)).alias("campo", "categoria"))

vocabulario = (
    longo(treino).filter(C("categoria").isNotNull())
    .groupBy("campo", "categoria").count()
    .withColumnRenamed("count", "frequencia_treino")
    .withColumn("manter", C("frequencia_treino") >= MIN_FREQ)
    .withColumn("execucao", F.lit(EXECUCAO))
)
vocabulario.write.format("delta").mode("overwrite").saveAsTable(VOCAB)
vocab = spark.table(VOCAB).filter(C("execucao") == EXECUCAO)
display(vocab.groupBy("campo").agg(F.count("*").alias("distintas"),
                                    contar(C("manter")).alias("mantidas")))

mapeadas = (
    longo(base).join(vocab.select("campo","categoria","manter"),
                     ["campo","categoria"], "left")
    .withColumn("valor",
        F.when(C("categoria").isNull(), "__AUSENTE__")
        .when(C("manter"), C("categoria")).otherwise("__OUTROS__"))
    .groupBy(CHAVE)
    .agg(*[F.max(F.when(C("campo") == nome, C("valor"))).alias(nome)
           for nome in CATEGORICAS])
)

# COMMAND ----------

mes = F.month("data_transacao") - 1
angulo = mes * (2.0 * pi / 12.0)
features = (
    base.drop(*CATEGORICAS).join(mapeadas, CHAVE, "left")
    .withColumn("log_area", F.log("area_m2"))
    .withColumn("idade_ausente", C("_idade").isNull().cast("int"))
    .withColumn("idade_anos", F.coalesce("_idade", F.lit(mediana)))
    .withColumn("meses_desde_2019", (ano - 2019) * 12 + mes)
    .withColumn("mes_seno", F.sin(angulo))
    .withColumn("mes_cosseno", F.cos(angulo))
    .withColumn("area_extrema_auditoria", ~C("area_m2").between(area_lo, area_hi))
    .withColumn("log_preco_alvo", F.log(ALVO))
    .withColumn("execucao", F.lit(EXECUCAO))
    .select(CHAVE, DIVISAO, "data_transacao", ALVO, "log_preco_alvo",
            *NUMERICAS, *CATEGORICAS, "area_extrema_auditoria", "execucao")
)
# Para comparar modelos em reais, reverter log_preco_alvo com exp antes das métricas.
# Ajustar qualquer padronização ou one-hot adicional apenas no treino no notebook 22.

# COMMAND ----------

def verificar(df):
    invalidos = [~finito(C(v).cast("double")) for v in NUMERICAS + [ALVO, "log_preco_alvo"]]
    invalidos += [C(v).isNull() for v in CATEGORICAS]
    invalidos += [~C("execucao").eqNullSafe(EXECUCAO)]
    r = df.agg(F.count("*").alias("n"), F.countDistinct(CHAVE).alias("unicos"),
               contar(reduce(lambda a,b: a | b, invalidos)).alias("falhas")).first()
    if r.n != sum(esperado.values()) or r.unicos != r.n or r.falhas:
        raise ValueError(f"Contagem, chaves ou atributos inválidos: {r}")

verificar(features)
features.write.format("delta").mode("overwrite").saveAsTable(DESTINO)
gravado = spark.table(DESTINO)
verificar(gravado)
if volumes(gravado) != esperado:
    raise ValueError("As contagens por período mudaram.")

# COMMAND ----------

# O identificador permite conferir se as três saídas pertencem à mesma execução.
parametros = spark.createDataFrame([(
    EXECUCAO, ALVO, NUMERICAS, CATEGORICAS, MIN_FREQ, mediana,
    area_lo, area_med, area_hi, idade_lo, idade_hi, preco_lo, preco_med, preco_hi
)], ["execucao","alvo","numericas","categoricas","frequencia_minima","idade_mediana",
     "area_p01","area_p50","area_p99","idade_p01","idade_p99",
     "preco_p01","preco_p50","preco_p99"])
parametros.write.format("delta").mode("overwrite").saveAsTable(PARAM)
if spark.table(PARAM).first()["execucao"] != EXECUCAO:
    raise ValueError("Parâmetros de outra execução.")

display(gravado.groupBy(DIVISAO).agg(
    F.count("*").alias("total"), F.sum("idade_ausente").alias("idades_imputadas"),
    contar(C("area_extrema_auditoria")).alias("areas_extremas"),
    *[contar(C(v) == "__AUSENTE__").alias(v + "_ausente") for v in CATEGORICAS],
    *[contar(C(v) == "__OUTROS__").alias(v + "_outros") for v in CATEGORICAS]
).orderBy(DIVISAO))

print("RESUMO DO NOTEBOOK 21")
for grupo in ["TREINO", "VALIDACAO", "TESTE"]:
    print(f"{grupo}: {esperado[grupo]:,}")
print(f"Total reconciliado: {sum(esperado.values()):,}")
print(f"Idade mediana aplicada: {mediana:.1f} anos")
print(f"Área P1/P99: {area_lo:.2f} / {area_hi:.2f} m²")
print(f"Preditores: {len(NUMERICAS)} numéricos e {len(CATEGORICAS)} categóricos")
print(f"Base: {DESTINO}")
print(f"Parâmetros: {PARAM}")
print(f"Vocabulário: {VOCAB}")
