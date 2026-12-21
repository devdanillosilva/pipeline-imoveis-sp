# Databricks notebook source
# Execute numa célula Python com o modelo confiável gerado pelo seu notebook 22.
import json, joblib, numpy as np
pasta = "/Volumes/workspace/gold/modelos_imoveis/aptos/44f24bf2b60e46cb90574ae0dbece5ec/"
with open(pasta+"contrato.json", encoding="utf8") as f:
    meta = json.load(f)
import sklearn
if meta["modelo"] != "Ridge" or meta["execucao"] != pasta.split("/")[-2]:
    raise ValueError("Confira a pasta e o contrato da execução Ridge.")
print("scikit-learn local e original:", sklearn.__version__, meta["dependencias"]["scikit-learn"])
if sklearn.__version__ != meta["dependencias"]["scikit-learn"]:
    raise ValueError("Use a versão de scikit-learn indicada no contrato antes de carregar.")
pipe = joblib.load(pasta+"modelo.joblib")
prep = pipe.named_steps["entrada"]
sc = prep.named_transformers_["numeros"]
enc = prep.named_transformers_["categorias"]
reg = pipe.named_steps["modelo"]
p = meta["parametros_21"]
b = reg.coef_.astype(float)
k = len(sc.mean_)
w = b[:k] / sc.scale_
out = dict(id=meta["execucao"], intercepto=float(reg.intercept_ - w @ sc.mean_),
           pesos=dict(zip(p["numericas"],w.tolist())), idade=p["idade_mediana"], categorias={})
for nome, valores in zip(p["categoricas"],enc.categories_):
    out["categorias"][nome] = dict(zip(valores.tolist(), b[k:k+len(valores)].tolist()))
    k += len(valores)
assert k == len(b)
# Validar mesmo se o notebook 21 tiver sido reexecutado. Só usar registros sintéticos.
import pandas as pd
amostra = []
for i in range(100):
    angulo = 2*np.pi*(i%12)/12
    area = 35 + i*3
    nums = [area, np.log(area), p["idade_mediana"] if i%2 else i, i%2,
            i%84, np.sin(angulo), np.cos(angulo)]
    linha = dict(zip(p["numericas"], map(np.float32, nums)))
    for n, valores in zip(p["categoricas"], enc.categories_):
        linha[n] = valores[i % len(valores)] if i%3 else "__OUTROS__"
    amostra.append(linha)
x = pd.DataFrame(amostra)[meta["atributos"]]
z = np.array([out["intercepto"] + sum(row[n]*v for n,v in out["pesos"].items())
     + sum(d.get(row[n],0.) for n,d in out["categorias"].items()) for row in x.to_dict("records")])
original = pipe.predict(x)
np.testing.assert_allclose(z, original, atol=1e-4, rtol=0)
print("100 testes de equivalência aprovados. Maior diferença em log:", max(abs(z-original)))
# Não exportar os registros de treino. O JSON contém parâmetros do modelo.
with open(pasta+"ridge.json","w",encoding="utf8") as f:
    json.dump(out,f,ensure_ascii=False,allow_nan=False)
print("Baixe no Catalog Explorer:", pasta+"ridge.json")
