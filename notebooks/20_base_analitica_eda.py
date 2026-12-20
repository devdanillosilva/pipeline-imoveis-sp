# Databricks notebook source
# MAGIC %md
# MAGIC # 20 — Base analítica e análise exploratória
# MAGIC Unidade: transação de ITBI. Valores declarados nominais em reais.
# MAGIC A tabela mantém as transações de 2019–2025, inclusive as inelegíveis.
# MAGIC A análise de preços usa apenas apartamentos de 2019–2023.
# MAGIC Reservar 2024 para validação e 2025 para teste final.

# COMMAND ----------

from pyspark.sql import functions as F
import matplotlib.pyplot as plt
import numpy as np

FONTE = "workspace.gold.fato_itbi_enriquecida_geo"
DESTINO = "workspace.gold.base_analitica_imoveis"
c = F.col
campos = """
hash_conteudo numero_cadastro_sql data_transacao ano_transacao ano_arquivo
natureza_transacao_codigo natureza_transacao_descricao proporcao_transmitida_percentual
valor_transacao_declarado area_construida_m2 uso_iptu descricao_uso_iptu
descricao_padrao_iptu cep bairro bairro_geo origem_bairro_geo setor quadra setor_quadra
tipo_correspondencia_iptu ano_exercicio_iptu defasagem_cadastral_anos
flag_cadastro_posterior_transacao flag_cep_divergente idade_estimada_na_transacao
area_construida_iptu tipo_de_uso_do_imovel_iptu tipo_de_padrao_da_construcao_iptu
""".split()
fonte = spark.table(FONTE)
faltam = sorted(set(campos) - set(fonte.columns))
if faltam:
    raise ValueError(f"Verifique a versão da tabela do notebook 19. Faltam {faltam}")

def contar(cond):
    return F.count(F.when(cond, 1))

def resumo(df):
    return {r.ano_transacao: r.n for r in
            df.groupBy("ano_transacao").agg(F.count("*").alias("n")).collect()}

anos = resumo(fonte)
periodo = {a:n for a,n in anos.items() if a is not None and 2019 <= a <= 2025}
if set(periodo) != set(range(2019, 2026)):
    raise ValueError(f"Exercícios incompletos: {periodo}")
print(f"Total de origem: {sum(anos.values()):,}")
print(f"Fora do período: {sum(anos.values()) - sum(periodo.values()):,}")

# COMMAND ----------

# Usar a classificação e área da própria transação. O IPTU fica para comparação.
# Segmentação textual exploratória. Revisar a tabela de usos antes do notebook 21.
uso = F.upper(F.trim(c("descricao_uso_iptu")))
segmento = (
    F.when(uso.rlike(r"^APARTAMENTO( |$)"), "APARTAMENTO")
    .when(uso.rlike(r"^TERRENO( |$)"), "TERRENO")
    .when(uso.rlike(r"^RESID[ÊE]NCIA( EM CONDOM[ÍI]NIO.*)?$|^CASA( |$)"), "CASA")
    .when(uso.rlike(r"^LOJA|^ESCRIT[ÓO]RIO|^COM[ÉE]RCIO|^HOTEL"), "COMERCIAL")
    .otherwise("OUTROS_OU_INDEFINIDOS")
)
p = c("proporcao_transmitida_percentual")
preco = c("valor_transacao_declarado")
area = c("area_construida_m2")
ano = c("ano_transacao")
base = (
    fonte.select(*campos).filter(ano.between(2019, 2025))
    .withColumn("segmento", segmento)
    .withColumn("particao_temporal",
                F.when(ano <= 2023, "TREINO").when(ano == 2024, "VALIDACAO").otherwise("TESTE"))
    .withColumn("tipo_transferencia",
                F.when(p == 100, "INTEGRAL").when((p > 0) & (p < 100), "PARCIAL")
                .otherwise("AUSENTE_OU_INVALIDA"))
    .withColumn("idade_eda", F.when(
        (c("flag_cadastro_posterior_transacao") == False)
        & (c("ano_exercicio_iptu") <= ano)
        & (c("idade_estimada_na_transacao") >= 0), c("idade_estimada_na_transacao")))
    .withColumn("cep5_itbi", F.when(c("cep").rlike(r"^[0-9]{8}$") & (c("cep") != "00000000"),
                                   F.substring("cep", 1, 5)))
    .withColumn("flag_area_divergente",
                (area > 0) & (c("area_construida_iptu") > 0) & (area != c("area_construida_iptu")))
)

# COMMAND ----------

# O motivo é o primeiro critério reprovado. Não excluir automaticamente por bairro
# ausente, idade ausente, falta de IPTU ou limites estatísticos de preço.
motivo = (
    F.when(c("data_transacao").isNull() | (F.year("data_transacao") != ano), "01_DATA")
    .when(~c("natureza_transacao_codigo").eqNullSafe(1), "02_FORA_COMPRA_VENDA")
    .when(c("tipo_transferencia") == "PARCIAL", "03_PARCIAL")
    .when(c("tipo_transferencia") != "INTEGRAL", "04_PROPORCAO_INVALIDA")
    .when(preco.isNull() | (preco <= 0), "05_VALOR_INVALIDO")
    .when(c("segmento") != "APARTAMENTO", "06_OUTRO_SEGMENTO")
    .when(area.isNull() | (area <= 0), "07_AREA_INVALIDA")
    .otherwise("ELEGIVEL")
)
base = (
    base.withColumn("motivo_selecao", motivo)
    .withColumn("elegivel_modelo", c("motivo_selecao") == "ELEGIVEL")
    .withColumn("preco_venda", F.when(c("elegivel_modelo"), preco.cast("double")))
    .withColumn("area_m2", F.when(c("elegivel_modelo"), area.cast("double")))
    .withColumn("preco_m2_eda", F.when(c("area_m2") > 0, c("preco_venda") / c("area_m2")))
)
# Nunca usar preço por m², valor declarado ou outros derivados do alvo como preditores.
display(base.groupBy("natureza_transacao_codigo", "natureza_transacao_descricao",
                     "tipo_transferencia").count().orderBy(F.desc("count")).limit(30))
display(base.groupBy("segmento", "uso_iptu", "descricao_uso_iptu").count()
        .orderBy(F.desc("count")).limit(40))
display(base.groupBy("motivo_selecao").count().orderBy("motivo_selecao"))

# COMMAND ----------

def validar(df):
    if resumo(df) != periodo:
        raise ValueError("As contagens anuais divergiram da origem.")
    r = df.agg(F.countDistinct("hash_conteudo").alias("unicos"),
               contar(c("elegivel_modelo") & (c("preco_m2_eda").isNull()
                       | (c("preco_m2_eda") <= 0))).alias("falhas")).first()
    if r.unicos != sum(periodo.values()) or r.falhas:
        raise ValueError(f"Hash ausente, repetido ou preço por m² inválido: {r}")
    volumes = resumo(df.filter("elegivel_modelo"))
    if set(volumes) != set(periodo):
        raise ValueError(f"Sem apartamentos elegíveis em algum ano. Confira usos e percentuais: {volumes}")
    return volumes

volumes = validar(base)
base.write.format("delta").mode("overwrite").saveAsTable(DESTINO)
gravado = spark.table(DESTINO)
if validar(gravado) != volumes:
    raise ValueError("A gravação alterou as contagens de elegíveis.")
aptos = gravado.filter("elegivel_modelo")
display(aptos.groupBy("ano_transacao", "particao_temporal").agg(
    F.count("*").alias("apartamentos"), F.count("idade_eda").alias("com_idade"),
    F.count("bairro_geo").alias("com_bairro"), contar(c("origem_bairro_geo") == "INFERIDO").alias("inferidos"),
    contar(c("flag_area_divergente")).alias("areas_distintas")
).orderBy("ano_transacao"))
treino = aptos.filter(c("particao_temporal") == "TREINO")

# COMMAND ----------

# Estatísticas e extremos. Percentis aproximados para inspeção, sem exclusões.
variaveis = ["preco_venda", "area_m2", "preco_m2_eda", "idade_eda"]
quantis = [0.01, 0.25, 0.50, 0.75, 0.99]
expressoes = []
for v in variaveis:
    expressoes.extend([
        F.count(v).alias(v+"_n"), F.avg(v).alias(v+"_media"),
        F.stddev_samp(v).alias(v+"_dp"), F.min(v).alias(v+"_min"),
        F.max(v).alias(v+"_max"), F.percentile_approx(v, quantis, 10000).alias(v+"_q")
    ])
estat = treino.agg(*expressoes).first().asDict()
limites = {}
for v in variaveis:
    if not estat[v+"_n"]:
        print(f"{v} sem valores disponíveis")
        continue
    q = estat[v+"_q"]
    limites[v] = (float(q[0]), float(q[-1]))
    print(f"{v} | n={estat[v+'_n']:,} | média={estat[v+'_media']:.2f} | "
          f"desvio={estat[v+'_dp']} | mínimo={estat[v+'_min']} | máximo={estat[v+'_max']}")
    print("P1, P25, P50, P75, P99", [round(float(x), 2) for x in q])

extremo = F.lit(False)
for v, (lo, hi) in limites.items():
    extremo = extremo | F.coalesce(~c(v).between(lo, hi), F.lit(False))
display(treino.filter(extremo).select("ano_transacao","segmento",*variaveis)
        .orderBy(F.desc("preco_m2_eda")).limit(15))

# COMMAND ----------

# Os gráficos usam agregações pequenas e uma amostra limitada. Sem coleta integral.
def perfil(chave, minimo=1):
    return treino.groupBy(chave).agg(
        F.count("*").alias("n"),
        F.percentile_approx("preco_venda", 0.5).alias("mediana"),
        F.percentile_approx("preco_m2_eda", 0.5).alias("m2")
    ).filter(c(chave).isNotNull() & (c("n") >= minimo))

anual = perfil("ano_transacao").orderBy("ano_transacao").collect()
padroes = perfil("descricao_padrao_iptu", 30).orderBy(F.desc("n"),"descricao_padrao_iptu").limit(8).collect()
locais = perfil("cep5_itbi", 30).orderBy(F.desc("n"),"cep5_itbi").limit(10).collect()
amostra = (treino.select("hash_conteudo", *variaveis)
           .orderBy(F.xxhash64("hash_conteudo")).limit(10000).collect())
def vetor(v):
    return np.array([float(r[v]) if r[v] is not None else np.nan for r in amostra])

fig, ax = plt.subplots(3, 2, figsize=(15, 14), constrained_layout=True)
fig.suptitle("Apartamentos em São Paulo | Treino 2019–2023 | Valores nominais", fontsize=16)
x = [r.ano_transacao for r in anual]
ax[0,0].plot(x, [r.mediana/1000 for r in anual], marker="o", color="#126b65")
ax[0,0].set(xticks=x, title="Preço mediano anual", ylabel="R$ mil")
precos = vetor("preco_venda") / 1000
ax[0,1].hist(np.log10(precos), bins=45, color="#2b628f")
ax[0,1].set(title="Distribuição na amostra", xlabel="log10 do preço em R$ mil", ylabel="Transações")
for a, v, nome in [(ax[1,0],"area_m2","Área construída (m²)"), (ax[1,1],"idade_eda","Idade estimada (anos)")]:
    a.scatter(vetor(v), precos, s=5, alpha=.18, color="#126b65")
    a.set(yscale="log", xlabel=nome, ylabel="Preço (R$ mil, escala log)", title="Amostra de vendas")
ax[1,0].set_xscale("log")
for a, dados, nome in [(ax[2,0],padroes,"Padrões mais frequentes"), (ax[2,1],locais,"Prefixos de CEP mais frequentes")]:
    a.barh([str(r[0]) for r in dados], [r.m2 for r in dados], color="#2b628f")
    a.set(title=nome, xlabel="Mediana em R$/m² | mínimo de 30 vendas")
plt.show()

# COMMAND ----------

# Correlação de Pearson na amostra, com pares completos e variância positiva.
matriz = np.full((len(variaveis), len(variaveis)), np.nan)
for i, u in enumerate(variaveis):
    for j, v in enumerate(variaveis):
        a, b = vetor(u), vetor(v)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 1 and a[ok].std() > 0 and b[ok].std() > 0:
            matriz[i,j] = np.corrcoef(a[ok], b[ok])[0,1]
fig, ax = plt.subplots(figsize=(7,5), constrained_layout=True)
img = ax.imshow(matriz, cmap="RdBu", vmin=-1, vmax=1)
ax.set_xticks(range(4), variaveis, rotation=25)
ax.set_yticks(range(4), variaveis)
for (i,j), valor in np.ndenumerate(matriz):
    ax.text(j,i,f"{valor:.2f}" if np.isfinite(valor) else "—",ha="center",va="center",
            color="white" if abs(valor) > .6 else "black")
ax.set_title("Correlação de Pearson | Amostra de treino")
fig.colorbar(img, ax=ax)
plt.show()

# COMMAND ----------

print("RESUMO DA BASE ANALÍTICA")
print(f"Transações no período: {sum(periodo.values()):,}")
print(f"Apartamentos elegíveis: {sum(volumes.values()):,}")
print(f"Treino 2019–2023: {sum(n for a,n in volumes.items() if a <= 2023):,}")
print(f"Validação 2024: {volumes[2024]:,}")
print(f"Teste 2025: {volumes[2025]:,}")
print(f"Mediana de preço no treino: R$ {estat['preco_venda_q'][2]:,.2f}")
print(f"Mediana do m² no treino: R$ {estat['preco_m2_eda_q'][2]:,.2f}")
print(f"Tabela reconciliada: {DESTINO}")
