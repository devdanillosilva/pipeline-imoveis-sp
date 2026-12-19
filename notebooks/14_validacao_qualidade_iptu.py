# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 14 — Validação de qualidade do IPTU
# MAGIC
# MAGIC **Versão 2**
# MAGIC
# MAGIC Objetivos:
# MAGIC - Reconciliar Bronze e Silver.
# MAGIC - Validar a qualidade cadastral.
# MAGIC - Identificar inconsistências estruturais.
# MAGIC - Identificar registros com campos deslocados.
# MAGIC - Identificar registros com campos concatenados.
# MAGIC - Registrar exceções para auditoria.
# MAGIC - Disponibilizar registros elegíveis para a Gold.
# MAGIC
# MAGIC Nenhum registro será removido da Bronze ou da Silver.

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------

# Configurações

VERSAO = "v2"

TABELA_BRONZE = (
    "workspace.bronze.iptu_cadastro_raw"
)

TABELA_SILVER = (
    "workspace.silver.iptu_cadastro_tratado"
)

TABELA_VALIDACAO = (
    "workspace.silver.validacao_qualidade_iptu"
)

TABELA_EXCECOES = (
    "workspace.silver.iptu_excecoes_qualidade"
)

VIEW_ELEGIVEIS = (
    "workspace.silver.vw_iptu_cadastro_elegivel_gold"
)

ANOS_ESPERADOS = list(range(2019, 2026))

print(f"Versão: {VERSAO}")
print(f"Bronze: {TABELA_BRONZE}")
print(f"Silver: {TABELA_SILVER}")
print(f"Validação: {TABELA_VALIDACAO}")
print(f"Exceções: {TABELA_EXCECOES}")
print(f"View Gold: {VIEW_ELEGIVEIS}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Leitura das tabelas

# COMMAND ----------

df_bronze = spark.table(TABELA_BRONZE)

df_silver = spark.table(TABELA_SILVER)

total_bronze = df_bronze.count()

total_silver = df_silver.count()

print(f"Total da Bronze: {total_bronze:,}")
print(f"Total da Silver: {total_silver:,}")

# COMMAND ----------

# Reconciliação das camadas

if total_bronze != total_silver:
    raise ValueError(
        "A quantidade de registros da Silver "
        "não coincide com a Bronze."
    )

if total_silver == 0:
    raise ValueError(
        "A tabela Silver está vazia."
    )

print(
    "Contagem entre Bronze e Silver "
    "validada com sucesso."
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Validação do schema da Silver

# COMMAND ----------

colunas_obrigatorias = [
    "numero_do_contribuinte",
    "ano_do_exercicio",
    "ano_arquivo",
    "arquivo_origem",
    "data_do_cadastramento",
    "nome_de_logradouro_do_imovel",
    "complemento_do_imovel",
    "bairro_do_imovel",
    "referencia_do_imovel",
    "cep_do_imovel",
    "area_do_terreno",
    "area_construida",
    "area_ocupada",
    "valor_do_m2_do_terreno",
    "valor_do_m2_de_construcao",
    "ano_da_construcao_corrigido",
    "quantidade_de_pavimentos",
    "testada_para_calculo",
    "tipo_de_uso_do_imovel",
    "tipo_de_padrao_da_construcao",
    "tipo_de_terreno",
    "fator_de_obsolescencia",
    "fase_do_contribuinte",
]

colunas_ausentes = sorted(
    set(colunas_obrigatorias)
    - set(df_silver.columns)
)

if colunas_ausentes:
    raise ValueError(
        f"Colunas obrigatórias ausentes: "
        f"{colunas_ausentes}"
    )

print("Schema da Silver validado.")
print(f"Quantidade de colunas: {len(df_silver.columns)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Funções auxiliares de qualidade

# COMMAND ----------

def campo_ausente(coluna):
    valor = F.lower(
        F.trim(F.col(coluna))
    )

    return (
        valor.isNull()
        | valor.isin(
            "",
            "null",
            "none",
            "nan"
        )
    )


def condicao_segura(condicao):
    return F.coalesce(
        condicao,
        F.lit(False)
    )


def contar_condicao(condicao):
    return F.sum(
        F.when(
            condicao,
            1
        ).otherwise(0)
    )


def percentual(valor, total):
    if total == 0:
        return 0.0

    return round(
        (valor / total) * 100,
        8
    )


def status_zero(valor):
    return "OK" if valor == 0 else "ATENÇÃO"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Regras de qualidade cadastral

# COMMAND ----------

regra_sql_nulo = campo_ausente(
    "numero_do_contribuinte"
)

regra_sql_invalido = (
    ~regra_sql_nulo
    & ~condicao_segura(
        F.col(
            "numero_do_contribuinte"
        ).rlike(r"^\d{10}-\d$")
    )
)

regra_exercicio_invalido = (
    F.col("ano_do_exercicio").isNull()
    | F.col("ano_arquivo").isNull()
    | (
        F.col("ano_do_exercicio")
        != F.col("ano_arquivo")
    )
    | ~F.col("ano_arquivo").isin(ANOS_ESPERADOS)
)

regra_bairro_ausente = campo_ausente(
    "bairro_do_imovel"
)

regra_logradouro_ausente = campo_ausente(
    "nome_de_logradouro_do_imovel"
)

regra_data_ausente = (
    F.col("data_do_cadastramento").isNull()
)

regra_area_construida_negativa = condicao_segura(
    F.col("area_construida") < 0
)

regra_area_terreno_negativa = condicao_segura(
    F.col("area_do_terreno") < 0
)

regra_area_ocupada_negativa = condicao_segura(
    F.col("area_ocupada") < 0
)

regra_valor_m2_construcao_negativo = condicao_segura(
    F.col("valor_do_m2_de_construcao") < 0
)

regra_valor_m2_terreno_negativo = condicao_segura(
    F.col("valor_do_m2_do_terreno") < 0
)

regra_area_construida_nula = (
    F.col("area_construida").isNull()
)

regra_area_construida_zero = condicao_segura(
    F.col("area_construida") == 0
)

regra_testada_nula = (
    F.col("testada_para_calculo").isNull()
)

regra_fase_nula = (
    F.col("fase_do_contribuinte").isNull()
)

regra_ano_construcao_futuro = condicao_segura(
    F.col("ano_da_construcao_corrigido")
    > F.col("ano_do_exercicio")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Identificação de estruturas deslocadas
# MAGIC
# MAGIC Regra criada após a auditoria do Notebook 15.
# MAGIC
# MAGIC Nos registros identificados em 2024:
# MAGIC - O CEP aparece no campo de referência.
# MAGIC - O campo de CEP recebe um valor incompatível.
# MAGIC - A testada torna-se nula após conversão.
# MAGIC - O fator de obsolescência recebe um ano.
# MAGIC - A fase do contribuinte fica nula.

# COMMAND ----------

referencia_com_formato_cep = condicao_segura(
    F.trim(
        F.col("referencia_do_imovel")
    ).rlike(r"^\d{5}-?\d{3}$")
)

cep_fora_do_formato = (
    ~condicao_segura(
        F.trim(
            F.col("cep_do_imovel")
        ).rlike(r"^\d{5}-?\d{3}$")
    )
)

fator_com_formato_ano = condicao_segura(
    F.col("fator_de_obsolescencia")
    .between(1800, 2100)
)

regra_estrutura_deslocada = condicao_segura(
    referencia_com_formato_cep
    & cep_fora_do_formato
    & regra_testada_nula
    & fator_com_formato_ano
    & regra_fase_nula
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Identificação de campos concatenados
# MAGIC
# MAGIC Identifica registros em que o complemento absorveu
# MAGIC múltiplos campos do CSV e os campos posteriores
# MAGIC permaneceram nulos.

# COMMAND ----------

complemento = F.coalesce(
    F.col("complemento_do_imovel"),
    F.lit("")
)

quantidade_delimitadores = (
    F.length(complemento)
    - F.length(
        F.regexp_replace(
            complemento,
            ";",
            ""
        )
    )
)

regra_campos_concatenados = condicao_segura(
    (quantidade_delimitadores >= 5)
    & campo_ausente("cep_do_imovel")
    & F.col("area_do_terreno").isNull()
    & F.col("area_construida").isNull()
    & F.col("area_ocupada").isNull()
    & F.col("testada_para_calculo").isNull()
    & F.col("tipo_de_uso_do_imovel").isNull()
    & F.col("fase_do_contribuinte").isNull()
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Classificação das regras de qualidade
# MAGIC
# MAGIC Regras bloqueantes impedem a entrada na Gold.
# MAGIC Regras informativas são mantidas para análise.

# COMMAND ----------

regras_bloqueantes = {
    "SQL_NULO":
        regra_sql_nulo,

    "SQL_INVALIDO":
        regra_sql_invalido,

    "EXERCICIO_INVALIDO":
        regra_exercicio_invalido,

    "AREA_CONSTRUIDA_NEGATIVA":
        regra_area_construida_negativa,

    "AREA_TERRENO_NEGATIVA":
        regra_area_terreno_negativa,

    "AREA_OCUPADA_NEGATIVA":
        regra_area_ocupada_negativa,

    "VALOR_M2_CONSTRUCAO_NEGATIVO":
        regra_valor_m2_construcao_negativo,

    "VALOR_M2_TERRENO_NEGATIVO":
        regra_valor_m2_terreno_negativo,

    "ESTRUTURA_DESLOCADA":
        regra_estrutura_deslocada,

    "CAMPOS_CONCATENADOS":
        regra_campos_concatenados,
}

regras_informativas = {
    "BAIRRO_AUSENTE":
        regra_bairro_ausente,

    "LOGRADOURO_AUSENTE":
        regra_logradouro_ausente,

    "DATA_CADASTRAMENTO_AUSENTE":
        regra_data_ausente,

    "AREA_CONSTRUIDA_NULA":
        regra_area_construida_nula,

    "AREA_CONSTRUIDA_ZERO":
        regra_area_construida_zero,

    "TESTADA_NULA":
        regra_testada_nula,

    "FASE_CONTRIBUINTE_NULA":
        regra_fase_nula,

    "ANO_CONSTRUCAO_FUTURO":
        regra_ano_construcao_futuro,
}

# COMMAND ----------

# Construção dos motivos de qualidade

motivos_bloqueantes = [
    F.when(
        condicao_segura(condicao),
        F.lit(nome)
    )
    for nome, condicao
    in regras_bloqueantes.items()
]

motivos_informativos = [
    F.when(
        condicao_segura(condicao),
        F.lit(nome)
    )
    for nome, condicao
    in regras_informativas.items()
]

df_classificado = (
    df_silver
    .withColumn(
        "motivo_qualidade",
        F.concat_ws(
            "; ",
            *motivos_bloqueantes
        )
    )
    .withColumn(
        "alerta_qualidade",
        F.concat_ws(
            "; ",
            *motivos_informativos
        )
    )
    .withColumn(
        "elegivel_gold",
        F.length(
            F.col("motivo_qualidade")
        ) == 0
    )
    .withColumn(
        "versao_validacao",
        F.lit(VERSAO)
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Cálculo consolidado dos indicadores
# MAGIC
# MAGIC Utiliza uma agregação para calcular os indicadores,
# MAGIC reduzindo leituras repetidas da tabela Silver.

# COMMAND ----------

todas_regras = {
    **regras_bloqueantes,
    **regras_informativas,
}

expressoes_qualidade = [
    contar_condicao(
        condicao_segura(condicao)
    ).alias(nome.lower())
    for nome, condicao
    in todas_regras.items()
]

metricas = (
    df_classificado
    .agg(
        F.count("*").alias("total"),

        contar_condicao(
            F.col("elegivel_gold")
        ).alias("total_elegiveis"),

        contar_condicao(
            ~F.col("elegivel_gold")
        ).alias("total_excecoes"),

        *expressoes_qualidade
    )
    .first()
    .asDict()
)

total_elegiveis = int(
    metricas["total_elegiveis"]
)

total_excecoes = int(
    metricas["total_excecoes"]
)

print("=" * 80)
print("INDICADORES DE QUALIDADE DO IPTU")
print("=" * 80)

for nome, valor in metricas.items():
    print(f"{nome}: {valor:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Validação dos anos disponíveis

# COMMAND ----------

anos_encontrados = [
    linha["ano_arquivo"]
    for linha in (
        df_silver
        .select("ano_arquivo")
        .distinct()
        .orderBy("ano_arquivo")
        .collect()
    )
]

anos_ausentes = sorted(
    set(ANOS_ESPERADOS)
    - set(anos_encontrados)
)

print(f"Anos encontrados: {anos_encontrados}")
print(f"Anos ausentes: {anos_ausentes}")

if anos_ausentes:
    raise ValueError(
        f"Existem anos ausentes: {anos_ausentes}"
    )

print("Todos os anos esperados estão presentes.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Validação de duplicidades
# MAGIC
# MAGIC A granularidade candidata para a Gold é uma linha
# MAGIC por SQL do imóvel e exercício fiscal.

# COMMAND ----------

df_chaves_duplicadas = (
    df_classificado
    .filter(F.col("elegivel_gold"))
    .withColumn(
        "sql_normalizado",
        F.regexp_replace(
            F.col("numero_do_contribuinte"),
            "-",
            ""
        )
    )
    .groupBy(
        "sql_normalizado",
        "ano_do_exercicio"
    )
    .count()
    .filter(F.col("count") > 1)
)

metricas_duplicidade = (
    df_chaves_duplicadas
    .agg(
        F.count("*").alias(
            "grupos_duplicados"
        ),
        F.coalesce(
            F.sum("count"),
            F.lit(0)
        ).alias(
            "registros_duplicados"
        ),
        F.coalesce(
            F.sum(
                F.col("count") - 1
            ),
            F.lit(0)
        ).alias(
            "registros_excedentes"
        )
    )
    .first()
    .asDict()
)

grupos_duplicados = int(
    metricas_duplicidade["grupos_duplicados"]
)

registros_duplicados = int(
    metricas_duplicidade["registros_duplicados"]
)

registros_excedentes = int(
    metricas_duplicidade["registros_excedentes"]
)

print(
    f"Grupos duplicados: "
    f"{grupos_duplicados:,}"
)

print(
    f"Registros envolvidos: "
    f"{registros_duplicados:,}"
)

print(
    f"Registros excedentes: "
    f"{registros_excedentes:,}"
)

if grupos_duplicados > 0:
    display(
        df_chaves_duplicadas
        .orderBy(F.desc("count"))
        .limit(20)
    )

    raise ValueError(
        "Foram identificadas duplicidades entre "
        "os registros elegíveis. Revisar antes "
        "de disponibilizar a Gold."
    )

print("Unicidade da chave SQL + exercício validada.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Reconciliação dos registros classificados

# COMMAND ----------

print(f"Total da Silver: {total_silver:,}")

print(
    f"Total de exceções: "
    f"{total_excecoes:,}"
)

print(
    f"Total elegível para a Gold: "
    f"{total_elegiveis:,}"
)

if (
    total_elegiveis + total_excecoes
    != total_silver
):
    raise ValueError(
        "A soma dos registros elegíveis e das "
        "exceções não corresponde à Silver."
    )

print("Classificação reconciliada com sucesso.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Construção da tabela de indicadores

# COMMAND ----------

resumo = []


def adicionar_indicador(
    indicador,
    valor,
    status,
    categoria
):
    resumo.append({
        "indicador": indicador,
        "valor": int(valor),
        "percentual_silver": percentual(
            valor,
            total_silver
        ) if categoria != "CONTROLE" else 0.0,
        "status": status,
        "categoria": categoria,
        "versao_validacao": VERSAO,
    })


adicionar_indicador(
    "total_bronze",
    total_bronze,
    "OK",
    "CONTROLE"
)

adicionar_indicador(
    "total_silver",
    total_silver,
    "OK",
    "CONTROLE"
)

adicionar_indicador(
    "anos_ausentes",
    len(anos_ausentes),
    status_zero(len(anos_ausentes)),
    "CONTROLE"
)

for nome in regras_bloqueantes:
    valor = metricas[nome.lower()]

    adicionar_indicador(
        nome.lower(),
        valor,
        status_zero(valor),
        "BLOQUEANTE"
    )

for nome in regras_informativas:
    valor = metricas[nome.lower()]

    adicionar_indicador(
        nome.lower(),
        valor,
        "INFORMATIVO",
        "INFORMATIVO"
    )

adicionar_indicador(
    "grupos_duplicados",
    grupos_duplicados,
    status_zero(grupos_duplicados),
    "CONTROLE"
)

adicionar_indicador(
    "registros_duplicados",
    registros_duplicados,
    status_zero(registros_duplicados),
    "DUPLICIDADE"
)

adicionar_indicador(
    "registros_excedentes",
    registros_excedentes,
    status_zero(registros_excedentes),
    "DUPLICIDADE"
)

adicionar_indicador(
    "total_excecoes",
    total_excecoes,
    status_zero(total_excecoes),
    "AUDITORIA"
)

adicionar_indicador(
    "total_elegiveis_gold",
    total_elegiveis,
    "OK",
    "ELEGIBILIDADE"
)

df_resumo = (
    spark.createDataFrame(resumo)
    .withColumn(
        "data_validacao",
        F.current_timestamp()
    )
)

# COMMAND ----------

# Gravação dos indicadores de qualidade

(
    df_resumo.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_VALIDACAO)
)

print(
    f"Tabela de validação criada: "
    f"{TABELA_VALIDACAO}"
)

display(
    spark.table(TABELA_VALIDACAO)
    .orderBy(
        "categoria",
        "indicador"
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Construção da tabela de exceções
# MAGIC
# MAGIC Preserva os registros inconsistentes para auditoria.
# MAGIC Nenhum registro é apagado da tabela Silver.

# COMMAND ----------

df_excecoes = (
    df_classificado
    .filter(
        ~F.col("elegivel_gold")
    )
    .withColumn(
        "data_validacao",
        F.current_timestamp()
    )
)

(
    df_excecoes.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TABELA_EXCECOES)
)

total_auditoria = (
    spark.table(TABELA_EXCECOES)
    .count()
)

print(
    f"Registros enviados para auditoria: "
    f"{total_auditoria:,}"
)

if total_auditoria != total_excecoes:
    raise ValueError(
        "A quantidade de registros na auditoria "
        "não coincide com as exceções identificadas."
    )

print("Tabela de auditoria validada.")

# COMMAND ----------

# Resumo das exceções por motivo

display(
    spark.table(TABELA_EXCECOES)
    .groupBy(
        "ano_arquivo",
        "motivo_qualidade"
    )
    .count()
    .orderBy(
        "ano_arquivo",
        "motivo_qualidade"
    )
)

# COMMAND ----------

# Amostra das exceções identificadas

display(
    spark.table(TABELA_EXCECOES)
    .select(
        "numero_do_contribuinte",
        "ano_arquivo",
        "arquivo_origem",
        "complemento_do_imovel",
        "bairro_do_imovel",
        "referencia_do_imovel",
        "cep_do_imovel",
        "area_construida",
        "testada_para_calculo",
        "tipo_de_uso_do_imovel",
        "fator_de_obsolescencia",
        "fase_do_contribuinte",
        "motivo_qualidade"
    )
    .limit(20)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Criação da view de elegibilidade para Gold
# MAGIC
# MAGIC A view disponibiliza os registros sem exceções
# MAGIC bloqueantes, utilizando a chave de imóvel e ano.
# MAGIC
# MAGIC O operador de igualdade segura permite comparar
# MAGIC também eventuais valores nulos.

# COMMAND ----------

# Confirma que a chave de origem não se repete.
# Essa validação impede que o anti join exclua registros
# legítimos que compartilhem uma chave com uma exceção.

chaves_origem_duplicadas = (
    df_silver
    .groupBy(
        "numero_do_contribuinte",
        "ano_arquivo"
    )
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)

if chaves_origem_duplicadas > 0:
    raise ValueError(
        "A chave de origem SQL + ano_arquivo "
        "não é única. Revisar a estratégia "
        "de exclusão das exceções."
    )

# COMMAND ----------

spark.sql(
    f"""
    CREATE OR REPLACE VIEW {VIEW_ELEGIVEIS}
    AS

    SELECT
        s.*

    FROM {TABELA_SILVER} s

    LEFT ANTI JOIN {TABELA_EXCECOES} e

        ON s.numero_do_contribuinte
           <=> e.numero_do_contribuinte

        AND s.ano_arquivo
            <=> e.ano_arquivo
    """
)

print(
    f"View de elegibilidade criada: "
    f"{VIEW_ELEGIVEIS}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15. Validação da view de elegibilidade

# COMMAND ----------

df_elegiveis = spark.table(
    VIEW_ELEGIVEIS
)

total_view = df_elegiveis.count()

print(
    f"Total esperado de elegíveis: "
    f"{total_elegiveis:,}"
)

print(
    f"Total encontrado na view: "
    f"{total_view:,}"
)

if total_view != total_elegiveis:
    raise ValueError(
        "A quantidade da view não coincide "
        "com a classificação de elegibilidade."
    )

if (
    total_view + total_auditoria
    != total_silver
):
    raise ValueError(
        "A reconciliação final não corresponde "
        "à quantidade da Silver."
    )

print("View de elegibilidade validada.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 16. Distribuição da qualidade por ano

# COMMAND ----------

df_por_ano = (
    df_classificado
    .groupBy("ano_arquivo")
    .agg(
        F.count("*").alias(
            "total_registros"
        ),

        contar_condicao(
            F.col("elegivel_gold")
        ).alias(
            "registros_elegiveis"
        ),

        contar_condicao(
            ~F.col("elegivel_gold")
        ).alias(
            "registros_excecao"
        ),

        contar_condicao(
            regra_estrutura_deslocada
        ).alias(
            "estrutura_deslocada"
        ),

        contar_condicao(
            regra_campos_concatenados
        ).alias(
            "campos_concatenados"
        ),

        contar_condicao(
            regra_bairro_ausente
        ).alias(
            "bairro_ausente"
        ),

        contar_condicao(
            regra_area_construida_zero
        ).alias(
            "area_construida_zero"
        ),

        contar_condicao(
            regra_ano_construcao_futuro
        ).alias(
            "ano_construcao_futuro"
        )
    )
    .withColumn(
        "pct_elegiveis",
        F.round(
            F.col("registros_elegiveis")
            / F.col("total_registros")
            * 100,
            8
        )
    )
    .withColumn(
        "pct_bairro_ausente",
        F.round(
            F.col("bairro_ausente")
            / F.col("total_registros")
            * 100,
            4
        )
    )
    .orderBy("ano_arquivo")
)

display(df_por_ano)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 17. Resumo final da validação

# COMMAND ----------

print("=" * 80)
print("VALIDAÇÃO DE QUALIDADE DO IPTU")
print("=" * 80)

print(f"Versão: {VERSAO}")

print(f"Total da Bronze: {total_bronze:,}")

print(f"Total da Silver: {total_silver:,}")

print(
    f"SQLs inválidos: "
    f"{metricas['sql_invalido']:,}"
)

print(
    f"SQLs nulos: "
    f"{metricas['sql_nulo']:,}"
)

print(
    f"Exercícios inválidos: "
    f"{metricas['exercicio_invalido']:,}"
)

print(
    f"Registros com estrutura deslocada: "
    f"{metricas['estrutura_deslocada']:,}"
)

print(
    f"Registros com campos concatenados: "
    f"{metricas['campos_concatenados']:,}"
)

print(
    f"Grupos duplicados: "
    f"{grupos_duplicados:,}"
)

print(
    f"Registros enviados para auditoria: "
    f"{total_auditoria:,}"
)

print(
    f"Registros elegíveis para a Gold: "
    f"{total_view:,}"
)

print(
    f"Percentual elegível: "
    f"{percentual(total_view, total_silver):.8f}%"
)

print("=" * 80)

print(
    "Validação de qualidade do IPTU "
    "concluída com sucesso."
)

print(f"Tabela de validação: {TABELA_VALIDACAO}")
print(f"Tabela de exceções: {TABELA_EXCECOES}")
print(f"View de elegibilidade: {VIEW_ELEGIVEIS}")

print("=" * 80)