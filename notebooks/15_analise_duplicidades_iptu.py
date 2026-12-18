# Databricks notebook source
# MAGIC %md
# MAGIC # 15 — Consistência cadastral do IPTU
# MAGIC Diagnóstico somente leitura. Nenhum cadastro será removido.

# COMMAND ----------
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

b = spark.table("workspace.bronze.iptu_cadastro_raw")
b = b.toDF(*[c.lower() for c in b.columns])
s = spark.table("workspace.silver.iptu_cadastro_tratado")
ano = "ano_arquivo"
ex = "ano_do_exercicio"
sql = "numero_do_contribuinte"
campos = [f.name for f in s.schema.fields
          if isinstance(f.dataType, NumericType) and f.name != ano]
if len(campos) != 16 or not set(campos).issubset(b.columns):
    raise ValueError(f"Confira os 16 campos numéricos da Silver: {campos}")

def contar(cond):
    return F.count(F.when(cond, 1))

# COMMAND ----------
# As ausências da origem seguem a convenção de limpeza do notebook 13.
def vazio(c):
    v = F.lower(F.trim(F.col(c)))
    return v.isNull() | v.isin("", "null", "none", "nan")

def perfil(df, origem):
    return {r[ano]: r.asDict() for r in df.groupBy(ano).agg(
        F.count("*").alias("total"),
        *[contar(vazio(c) if origem else F.col(c).isNull()).alias(c)
          for c in campos]
    ).collect()}

pb, ps = perfil(b, True), perfil(s, False)
if set(pb) != set(range(2019, 2026)) or set(pb) != set(ps):
    raise ValueError(f"Anos divergentes: Bronze {list(pb)}, Silver {list(ps)}")
auditoria = []
for a in sorted(pb):
    if pb[a]["total"] != ps[a]["total"]:
        raise ValueError(f"Contagem divergente em {a}")
    for c in campos:
        auditoria.append((a, c, pb[a][c], ps[a][c], ps[a][c]-pb[a][c]))
display(spark.createDataFrame(auditoria, [
    "ano", "campo", "ausentes_bronze", "nulos_silver", "diferenca"
]).orderBy(F.desc("diferenca"), "ano", "campo"))

# COMMAND ----------