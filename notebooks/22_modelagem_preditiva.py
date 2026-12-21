# Databricks notebook source
# MAGIC %md
# MAGIC # 22 — Previsão do valor declarado de venda de apartamentos em São Paulo
# MAGIC Treino 2019–2023, escolha pelo menor MAE de 2024 e avaliação única em 2025.
# MAGIC O vencedor permanece congelado, sem reajuste em 2024.
# MAGIC Atributos disponíveis na estimativa devem seguir o contrato do notebook 21.
# MAGIC Computação Python com memória para os dados no driver. Não usar SQL Warehouse.
# MAGIC Se faltarem bibliotecas, instalar em uma célula separada antes do Run All:
# MAGIC `%pip install catboost xgboost` e reiniciar o Python se necessário.
# MAGIC Os dois boosters são opcionais. Falhas de treino interrompem o processo.
# MAGIC Cada execução cria uma pasta própria e acrescenta resultados Delta com id único.

# COMMAND ----------

import os, sys, json, tempfile, shutil, time, platform
from uuid import uuid4
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score
from pyspark.sql import functions as F

SEED = 42
CPU = 2
ID = uuid4().hex
GOLD = "workspace.gold."
VOLUME = GOLD + "modelos_imoveis"
PASTA = "/Volumes/workspace/gold/modelos_imoveis/aptos/" + ID
METRICAS = GOLD + "metricas_modelagem_apartamentos"
PREVISOES = GOLD + "previsoes_apartamentos_2025"
FAIXAS = GOLD + "erros_por_faixa_apartamentos"
IMPORTANCIAS = GOLD + "importancia_apartamentos"
print("Execução", ID)

# COMMAND ----------

# Verificar a gravação antes do treinamento. Pode-se indicar um volume existente.
spark.sql(f"CREATE VOLUME IF NOT EXISTS {VOLUME}")
os.makedirs(PASTA, exist_ok=True)
with open(PASTA + "/iniciado.txt", "w") as arq:
    arq.write(ID)

param = spark.table(GOLD + "parametros_features_apartamentos").collect()
if len(param) != 1:
    raise ValueError("Parâmetros ambíguos. Revisar notebook 21.")
p = param[0].asDict()
NUM = list(p["numericas"])
CAT = list(p["categoricas"])
XCOL = NUM + CAT
Y = p["alvo"]
CHAVE = "hash_conteudo"
PART = "particao_temporal"
permitidas = {"area_m2","log_area","idade_anos","idade_ausente","meses_desde_2019",
              "mes_seno","mes_cosseno","padrao","cep5","setor_fiscal","setor_quadra_fiscal","bairro_itbi"}
if Y != "preco_venda" or len(XCOL) != 12 or set(XCOL) != permitidas:
    raise ValueError("Contrato de preditores diferente do notebook 21.")
dados = spark.table(GOLD + "features_apartamentos")
vocab = spark.table(GOLD + "categorias_features_apartamentos")
for df in (dados, vocab):
    if [r[0] for r in df.select("execucao").distinct().limit(2).collect()] != [p["execucao"]]:
        raise ValueError("Execuções incompatíveis nas tabelas do notebook 21.")
categorias = {k: [] for k in CAT}
for r in vocab.filter("manter").select("campo","categoria").collect():
    categorias[r.campo].append(r.categoria)

ano = F.year("data_transacao")
esperada = (F.when(ano.between(2019, 2023), "TREINO")
            .when(ano == 2024, "VALIDACAO").when(ano == 2025, "TESTE"))
if dados.filter(F.col(PART).isNull() | ~F.col(PART).eqNullSafe(esperada)).limit(1).count():
    raise ValueError("Partições temporais inconsistentes.")
volumes = {r[PART]: r["count"] for r in dados.groupBy(PART).count().collect()}
if set(volumes) != {"TREINO","VALIDACAO","TESTE"}:
    raise ValueError(volumes)
if dados.select(CHAVE).agg(F.countDistinct(CHAVE)).first()[0] != sum(volumes.values()):
    raise ValueError("Hash duplicado ou nulo.")
print("Volumes", volumes)

# COMMAND ----------

def carregar(grupo):
    d = (dados.filter(F.col(PART) == grupo).select(CHAVE, *XCOL, Y)
         .toPandas().sort_values(CHAVE).reset_index(drop=True))
    if len(d) != volumes[grupo] or d.isna().any().any():
        raise ValueError(f"Volume ou valores ausentes em {grupo}")
    for k in CAT:
        d[k] = d[k].astype(str).astype(object)
    for k in NUM:
        d[k] = d[k].astype("float32")
    y = d[Y].to_numpy(dtype=float)
    if not np.isfinite(d[NUM].to_numpy()).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Atributos inválidos ou alvo não positivo.")
    return d[XCOL], y, d[CHAVE].to_numpy()

xt, yt, _ = carregar("TREINO")
xv, yv, _ = carregar("VALIDACAO")

# COMMAND ----------

def disperso():
    return ColumnTransformer([
        ("numeros", StandardScaler(), NUM),
        ("categorias", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CAT)
    ], sparse_threshold=1.0)

def candidatos():
    yield "Mediana", DummyRegressor(strategy="median")
    yield "Ridge", Pipeline([("entrada", disperso()), ("modelo", Ridge(alpha=10., solver="lsqr"))])
    # Codificação compacta específica da floresta. A ordem das categorias é arbitrária.
    compacto = ColumnTransformer([
        ("numeros", "passthrough", NUM),
        ("categorias", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)
    ])
    yield "RandomForest", Pipeline([
        ("entrada", compacto),
        ("modelo", RandomForestRegressor(n_estimators=100, max_depth=19, min_samples_leaf=5,
                 max_features=0.8, max_samples=0.75, random_state=SEED, n_jobs=CPU))
    ])
    try:
        from xgboost import XGBRegressor
    except (ImportError, OSError) as e:
        print("XGBoost indisponível", e)
    else:
        yield "XGBoost", Pipeline([("entrada", disperso()), ("modelo", XGBRegressor(
            n_estimators=350, learning_rate=0.075, max_depth=7, subsample=0.85,
            tree_method="hist", objective="reg:squarederror", n_jobs=CPU, random_state=SEED))])
    try:
        from catboost import CatBoostRegressor
    except (ImportError, OSError) as e:
        print("CatBoost indisponível", e)
    else:
        yield "CatBoost", CatBoostRegressor(
            iterations=450, depth=7, learning_rate=0.08, loss_function="RMSE",
            cat_features=CAT, random_seed=SEED, thread_count=CPU,
            allow_writing_files=False, verbose=False)

def prever(modelo, x):
    # Todos os modelos aprendem log natural do preço.
    pred = np.exp(np.asarray(modelo.predict(x), dtype=float).reshape(-1))
    if len(pred) != len(x) or not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError("Previsões inválidas.")
    return pred

def metricas(y, pred):
    erro = pred-y
    ape = 100*np.abs(erro)/y
    return dict(n=int(len(y)), mae=float(np.mean(abs(erro))),
                rmse=float(np.sqrt(np.mean(erro**2))), mape=float(np.mean(ape)),
                mdape=float(np.median(ape)), r2=float(r2_score(y,pred)) if len(y)>1 else None,
                vies=float(erro.mean()),
                **{f"ate_{t}_pct":float(100*np.mean(ape <= t)) for t in (5,10,15,20)})

# COMMAND ----------

resultados = []
melhor_mae = np.inf
for nome, modelo in candidatos():
    inicio = time.monotonic()
    print("Treinando", nome, flush=True)
    modelo.fit(xt, np.log(yt))
    m = metricas(yv, prever(modelo, xv))
    resultados.append(dict(execucao=ID, modelo=nome, etapa="VALIDACAO_2024", **m))
    print(f"{nome} | MAE R$ {m['mae']:,.2f} | {time.monotonic()-inicio:.1f} s")
    if m["mae"] < melhor_mae:
        vencedor, melhor, melhor_mae = nome, modelo, m["mae"]
    del modelo

print(pd.DataFrame(resultados).drop(columns="execucao").sort_values("mae").round(3).to_string(index=False))
print("Vencedor pelo MAE de 2024", vencedor)
del xt, yt

# COMMAND ----------

# Importância por permutação em 2024. Permutar juntas as representações correlatas.
grupos = {
    "Area":["area_m2","log_area"], "Idade":["idade_anos","idade_ausente"],
    "Tempo":["meses_desde_2019","mes_seno","mes_cosseno"],
    "Localizacao":["cep5","bairro_itbi","setor_fiscal","setor_quadra_fiscal"],
    "Padrao":["padrao"]
}
rng = np.random.default_rng(SEED)
idx = rng.choice(len(xv), min(5000,len(xv)), replace=False)
amostra = xv.iloc[idx].reset_index(drop=True)
referencia = np.mean(abs(prever(melhor,amostra)-yv[idx]))
importancias = []
for grupo, cols in grupos.items():
    diferencas = []
    for _ in range(3):
        alterada = amostra.copy()
        ordem = rng.permutation(len(amostra))
        for col in cols:
            alterada[col] = amostra[col].to_numpy()[ordem]
        diferencas.append(np.mean(abs(prever(melhor,alterada)-yv[idx])) - referencia)
    importancias.append(dict(execucao=ID, modelo=vencedor, grupo=grupo,
                             aumento_mae=float(np.mean(diferencas))))
print(pd.DataFrame(importancias)[["grupo","aumento_mae"]].round(2).to_string(index=False))

# COMMAND ----------

# Salvar localmente antes de copiar para o volume. Carregar somente arquivos confiáveis.
pacotes = ["numpy","pandas","scipy","scikit-learn","joblib"]
if vencedor in ("CatBoost","XGBoost"):
    pacotes.append(vencedor.lower())
meta = dict(execucao=ID, modelo=vencedor, atributos=XCOL, alvo=Y,
            transformacao="log natural, inverter com exp", parametros_21=p,
            categorias_mantidas=categorias, python=platform.python_version(),
            dependencias={k:version(k) for k in pacotes}, seed=SEED,
            treino="2019-2023", validacao="2024", teste="2025", criterio="min MAE 2024")
with tempfile.TemporaryDirectory() as tmp:
    arquivo = os.path.join(tmp, "modelo.joblib")
    joblib.dump(melhor, arquivo, compress=3)
    shutil.copyfile(arquivo, PASTA+"/modelo.joblib")
    with open(PASTA+"/contrato.json", "w", encoding="utf8") as arq:
        json.dump(meta, arq, ensure_ascii=False, indent=2)
    esperado = prever(melhor, amostra.iloc[:20])
    del melhor
    melhor = joblib.load(PASTA+"/modelo.joblib")
    np.testing.assert_allclose(prever(melhor, amostra.iloc[:20]), esperado, rtol=1e-6)
print("Recarga validada", PASTA)

# COMMAND ----------

# Somente agora acessar o alvo de 2025. Nenhuma nova seleção após esta célula.
xx, yy, hashes = carregar("TESTE")
pred = prever(melhor, xx)
final = metricas(yy,pred)
resultados.append(dict(execucao=ID, modelo=vencedor, etapa="TESTE_2025", **final))
erros = pred-yy
ape = 100*np.abs(erros)/yy
faixas = []
for dimensao, valores, limites in [
    ("preco_reais", yy, [0,250000,500000,750000,1000000,2000000,np.inf]),
    ("area_m2", xx["area_m2"].to_numpy(), [0,40,60,80,120,200,np.inf])
]:
    for a,b in zip(limites,limites[1:]):
        mask = (valores >= a) & (valores < b)
        if mask.any():
            faixas.append(dict(execucao=ID, modelo=vencedor, dimensao=dimensao,
                faixa=f"[{a}, {b})", limite_inferior=float(a), **metricas(yy[mask],pred[mask])))
    if sum(r["n"] for r in faixas if r["dimensao"]==dimensao) != len(yy):
        raise ValueError("Falha na soma das faixas.")
print(pd.DataFrame(faixas)[["dimensao","faixa","n","mae","mdape","vies"]].round(2).to_string(index=False))

# COMMAND ----------

def publicar(tabela, linhas):
    spark.createDataFrame(linhas).write.format("delta").mode("append").saveAsTable(tabela)
    n = spark.table(tabela).filter(F.col("execucao")==ID).count()
    if n != len(linhas):
        raise ValueError(f"Contagem inesperada em {tabela}. Execute desde o início com novo ID.")

registros = [dict(execucao=ID, modelo=vencedor, hash_conteudo=str(h),
                  preco_real=float(y), preco_previsto=float(z), erro_pct_absoluto=float(e))
             for h,y,z,e in zip(hashes, yy, pred, ape)]
publicar(PREVISOES, registros)
publicar(FAIXAS, faixas)
publicar(IMPORTANCIAS, importancias)
publicar(METRICAS, resultados)
with open(PASTA+"/resultado.json","w",encoding="utf8") as arq:
    json.dump(resultados, arq, ensure_ascii=False, indent=2)

# COMMAND ----------

fig, ax = plt.subplots(2,2,figsize=(14,10), constrained_layout=True)
valid = sorted(resultados[:-1],key=lambda r:r["mae"])
ax[0,0].barh([r["modelo"] for r in valid],[r["mae"]/1000 for r in valid],color="#226477")
ax[0,0].set(title="Validação 2024 | Menor é melhor", xlabel="MAE em R$ mil")
am = rng.choice(len(yy),min(8000,len(yy)),replace=False)
ax[0,1].scatter(yy[am],pred[am],alpha=.22,s=6)
lim = [min(yy[am].min(),pred[am].min()),max(yy[am].max(),pred[am].max())]
ax[0,1].plot(lim,lim,"--",color="tomato")
ax[0,1].set(xscale="log",yscale="log",xlabel="Declarado (R$)",ylabel="Previsto (R$)",title="Teste 2025 | Amostra em escala log")
lo,hi = np.percentile(erros,[1,99])
ax[1,0].hist(erros/1000,bins=60,range=(lo/1000,hi/1000),color="#226477")
ax[1,0].axvline(0,color="tomato")
ax[1,0].set(title="Teste 2025 | Erros entre P1 e P99",xlabel="Previsto menos declarado (R$ mil)")
ax[1,1].barh([r["grupo"] for r in importancias],[r["aumento_mae"] for r in importancias],color="#226477")
ax[1,1].set(title="Permutação em 2024 | Importância por grupo",xlabel="Aumento médio do MAE em R$")
fig.savefig(PASTA+"/avaliacao.png",dpi=150,bbox_inches="tight")
plt.show()

print("RESUMO DO NOTEBOOK 22")
print(f"Execução: {ID} | Vencedor: {vencedor} | MAE validação: R$ {melhor_mae:,.2f}")
print(f"Teste 2025: {len(yy):,} transações")
for k,v in final.items():
    if k != "n":
        print(f"{k}: {v:,.4f}")
print("Modelo e resultados:", PASTA)
