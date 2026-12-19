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
