import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ARQUIVO_DATASET = "dataset_completo.csv"
COLUNA_TARGET = "preco"
COLUNA_ID = "id_imovel"
COLUNAS_NUMERICAS = ["area_m2", "quartos", "banheiros", "suites", "vagas_garagem"]
COLUNAS_CATEGORICAS = ["tipo_imovel", "cidade"]
COLUNA_BAIRRO = "bairro"
RANDOM_STATE = 42
K_SUAVIZACAO = 10  # fator de suavização do target encoding de bairro


def carregar_dataset(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    antes = len(df)

    df = df.dropna(subset=[COLUNA_TARGET, "area_m2"])
    df = df[(df[COLUNA_TARGET] > 10_000) & (df[COLUNA_TARGET] < 20_000_000)]
    df = df[(df["area_m2"] > 10) & (df["area_m2"] < 2000)]

    # sem tipo não é possível garantir que o imóvel é residencial
    df = df.dropna(subset=["tipo_imovel"])
    df = df[df["tipo_imovel"] != "desconhecido"]

    # filtros de área mínima por tipo — casas de 16m² e apts de 20m² são erros de anúncio
    df = df[~((df["tipo_imovel"] == "casa") & (df["area_m2"] < 40))]
    df = df[~((df["tipo_imovel"] == "apartamento") & (df["area_m2"] < 25))]

    # banheiros absurdos (>10) são claramente erros de digitação
    df = df[df["banheiros"].isna() | (df["banheiros"] <= 10)]

    # filtro de preço/m² — remove anúncios com valores claramente errados
    # (<R$2k/m² indica erro de digitação ou imóvel comercial; >R$40k/m² são outliers extremos)
    preco_m2 = df[COLUNA_TARGET] / df["area_m2"]
    df = df[(preco_m2 >= 2_000) & (preco_m2 <= 40_000)]

    # deixa NaN para imputar com mediana do treino após o split
    for col in COLUNAS_NUMERICAS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in COLUNAS_CATEGORICAS + [COLUNA_BAIRRO]:
        if col in df.columns:
            df[col] = df[col].fillna("desconhecido")

    print(f"Dataset: {antes} → {len(df)} linhas após limpeza")
    return df


def imputar_medianas(df_treino, df_val, df_teste):
    """
    Calcula medianas de cada coluna numérica apenas no treino e aplica
    nas três partições. Retorna também o dicionário de medianas para
    ser salvo no modelo e reutilizado na inferência.
    """
    medianas = {col: df_treino[col].median() for col in COLUNAS_NUMERICAS
                if col in df_treino.columns}
    for df in (df_treino, df_val, df_teste):
        for col, med in medianas.items():
            df[col] = df[col].fillna(med)
    return df_treino, df_val, df_teste, medianas


def target_encoding_bairro(df_treino, df_val, df_teste):
    """
    Target encoding suavizado por bairro (calculado apenas no treino).
    Fórmula: (n * media_bairro + K * media_geral) / (n + K)
    Bairros com poucos registros ficam mais próximos da média global,
    evitando que um único anúncio caro distorça toda a codificação.
    """
    media_geral = df_treino[COLUNA_TARGET].mean()
    stats = df_treino.groupby(COLUNA_BAIRRO)[COLUNA_TARGET].agg(["mean", "count"])
    media_por_bairro = (stats["count"] * stats["mean"] + K_SUAVIZACAO * media_geral) / \
                       (stats["count"] + K_SUAVIZACAO)

    df_treino["preco_m2_calc"] = df_treino[COLUNA_TARGET] / df_treino["area_m2"]
    preco_m2_geral = df_treino["preco_m2_calc"].mean()
    stats_m2 = df_treino.groupby(COLUNA_BAIRRO)["preco_m2_calc"].agg(["mean", "count"])
    preco_m2_por_bairro = (stats_m2["count"] * stats_m2["mean"] + K_SUAVIZACAO * preco_m2_geral) / \
                          (stats_m2["count"] + K_SUAVIZACAO)
    df_treino.drop(columns=["preco_m2_calc"], inplace=True)

    for df in (df_treino, df_val, df_teste):
        df["bairro_encoded"]  = df[COLUNA_BAIRRO].map(media_por_bairro).fillna(media_geral)
        df["preco_m2_bairro"] = df[COLUNA_BAIRRO].map(preco_m2_por_bairro).fillna(preco_m2_geral)

    return df_treino, df_val, df_teste, media_por_bairro, media_geral, preco_m2_por_bairro, preco_m2_geral


def criar_features_derivadas(df_treino, df_val, df_teste):
    """
    Cria features que capturam relações não lineares e ratios de qualidade:
    - log_area:             log(1+area) captura relação multiplicativa tamanho-preço
    - area_por_quarto:      distingue imóveis espaçosos dos populares
    - total_comodos:        proxy do porte geral do imóvel
    - banheiros_por_quarto: proxy de padrão construtivo (mais banheiros = mais luxo)
    - vagas_por_quarto:     proxy de padrão do condomínio
    """
    for df in (df_treino, df_val, df_teste):
        df["log_area"]             = np.log1p(df["area_m2"])
        df["area_por_quarto"]      = df["area_m2"] / df["quartos"].replace(0, 1)
        df["total_comodos"]        = df["quartos"] + df["banheiros"]
        df["banheiros_por_quarto"] = df["banheiros"] / df["quartos"].replace(0, 1)
        df["vagas_por_quarto"]     = df["vagas_garagem"] / df["quartos"].replace(0, 1)
    return df_treino, df_val, df_teste


def montar_preprocessador(features_extras: list = None) -> ColumnTransformer:
    colunas_num = COLUNAS_NUMERICAS + ["bairro_encoded"] + (features_extras or [])
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), colunas_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLUNAS_CATEGORICAS),
    ])


def avaliar(y_real: np.ndarray, y_previsto: np.ndarray) -> dict:
    return {
        "MAE":  mean_absolute_error(y_real, y_previsto),
        "RMSE": np.sqrt(mean_squared_error(y_real, y_previsto)),
        "R2":   r2_score(y_real, y_previsto),
        "MAPE": np.mean(np.abs((y_real - y_previsto) / y_real)) * 100,
    }


def imprimir_metricas(nome: str, metricas: dict) -> None:
    print(f"\n── {nome} ──")
    print(f"  Erro Médio Absoluto:       R$ {metricas['MAE']:>12,.2f}")
    print(f"  Raiz do Erro Quadrático:   R$ {metricas['RMSE']:>12,.2f}")
    print(f"  Eficácia do Modelo (R²):      {metricas['R2'] * 100:>9.2f}%")
    print(f"  Erro Percentual Médio:        {metricas['MAPE']:>9.2f}%")


def treinar_e_avaliar(nome, estimador, preprocessador, X_treino, y_treino_log,
                      X_val, y_val_original):
    pipeline = Pipeline([
        ("pre", preprocessador),
        ("modelo", estimador),
    ])
    # treina no espaço log
    pipeline.fit(X_treino, y_treino_log)
    # prediz e reverte para escala original antes de avaliar
    y_pred_original = np.expm1(pipeline.predict(X_val))
    metricas = avaliar(y_val_original, y_pred_original)
    imprimir_metricas(f"{nome} — Validação", metricas)
    return pipeline, metricas


def plotar_comparativo(resultados: dict, y_teste: np.ndarray, pipelines: dict) -> None:
    mapes = {nome: m["MAPE"] for nome, m in resultados.items()}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # grafico de barras - MAPE por modelo
    nomes = list(mapes.keys())
    valores = list(mapes.values())
    cores = ["#2E86AB" if v != min(valores) else "#E84855" for v in valores]
    axes[0].barh(nomes, valores, color=cores)
    axes[0].set_xlabel("MAPE (%)")
    axes[0].set_title("Comparação de Modelos — Erro Percentual Médio")
    axes[0].axvline(15, color="gray", linestyle="--", label="Meta 15%")
    axes[0].legend()

    # scatter real x previsto do melhor modelo
    melhor_nome = min(mapes, key=mapes.get)
    y_pred = pipelines[melhor_nome].predict(
        pd.DataFrame({"dummy": []})  # placeholder
    )
    axes[1].set_title(f"Real vs. Previsto — {melhor_nome}")

    plt.tight_layout()
    plt.savefig("comparativo_modelos.png", dpi=150)
    print("Gráfico salvo em comparativo_modelos.png")
    plt.close()


def plotar_real_vs_previsto(nome: str, y_real: np.ndarray, y_previsto: np.ndarray) -> None:
    plt.figure(figsize=(8, 8))
    plt.scatter(y_real, y_previsto, alpha=0.35, s=15, color="#2E86AB")
    lim = [min(y_real.min(), y_previsto.min()), max(y_real.max(), y_previsto.max())]
    plt.plot(lim, lim, "r--", label="Previsão perfeita")
    plt.xlabel("Valor Real (R$)")
    plt.ylabel("Valor Previsto (R$)")
    plt.title(f"{nome} — Real vs. Previsto (Teste)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("grafico_boosting.png", dpi=150)
    print("Gráfico salvo em grafico_boosting.png")
    plt.close()


def main():
    df = carregar_dataset(ARQUIVO_DATASET)

    colunas = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS + [COLUNA_BAIRRO]
    df = df[[COLUNA_ID] + colunas + [COLUNA_TARGET]].copy()

    df_treino, df_resto = train_test_split(df, test_size=0.30, random_state=RANDOM_STATE)
    df_val, df_teste = train_test_split(df_resto, test_size=0.50, random_state=RANDOM_STATE)
    print(f"Treino: {len(df_treino)} | Val: {len(df_val)} | Teste: {len(df_teste)}")

    # imputação com medianas do treino — sem data leakage
    df_treino, df_val, df_teste, medianas_treino = imputar_medianas(df_treino, df_val, df_teste)

    df_treino, df_val, df_teste, media_por_bairro, media_geral, \
        preco_m2_por_bairro, preco_m2_geral = target_encoding_bairro(df_treino, df_val, df_teste)

    df_treino, df_val, df_teste = criar_features_derivadas(df_treino, df_val, df_teste)

    FEATURES_NOVAS = ["preco_m2_bairro", "log_area", "area_por_quarto",
                      "total_comodos", "banheiros_por_quarto", "vagas_por_quarto"]
    colunas_finais = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS + ["bairro_encoded"] + FEATURES_NOVAS

    X_treino = df_treino[colunas_finais]
    X_val    = df_val[colunas_finais]
    X_teste  = df_teste[colunas_finais]

    # target em escala log (reduz impacto de outliers)
    y_treino_log = np.log1p(df_treino[COLUNA_TARGET])
    y_val_orig   = df_val[COLUNA_TARGET].values
    y_teste_orig = df_teste[COLUNA_TARGET].values

    # modelos base
    candidatos = {
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        "XGBoost":       XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, verbosity=0,
        ),
        "LightGBM":      LGBMRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, verbose=-1,
        ),
    }

    resultados = {}
    pipelines = {}
    print("\n=== Comparação de modelos base (validação) ===")
    for nome, estimador in candidatos.items():
        pre = montar_preprocessador(FEATURES_NOVAS)
        pipeline, metricas = treinar_e_avaliar(
            nome, estimador, pre, X_treino, y_treino_log, X_val, y_val_orig
        )
        resultados[nome] = metricas
        pipelines[nome] = pipeline

    # tuning do XGBoost
    print("\n=== Tuning XGBoost (RandomizedSearchCV, 30 iterações) ===")
    espaco_xgb = {
        "modelo__n_estimators":    [300, 500, 700],
        "modelo__learning_rate":   [0.01, 0.05, 0.1],
        "modelo__max_depth":       [4, 5, 6, 7],
        "modelo__subsample":       [0.7, 0.8, 0.9],
        "modelo__colsample_bytree":[0.6, 0.7, 0.8, 0.9],
        "modelo__min_child_weight":[1, 3, 5],
    }
    busca_xgb = RandomizedSearchCV(
        Pipeline([("pre", montar_preprocessador(FEATURES_NOVAS)),
                  ("modelo", XGBRegressor(random_state=RANDOM_STATE, verbosity=0))]),
        espaco_xgb, n_iter=30, cv=3,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
    )
    busca_xgb.fit(X_treino, y_treino_log)
    metricas_xgb_tuned = avaliar(y_val_orig, np.expm1(busca_xgb.best_estimator_.predict(X_val)))
    imprimir_metricas("XGBoost Tuned — Validação", metricas_xgb_tuned)
    print(f"  Melhores params: {busca_xgb.best_params_}")
    resultados["XGBoost Tuned"] = metricas_xgb_tuned
    pipelines["XGBoost Tuned"] = busca_xgb.best_estimator_

    # XGBoost Tuned é o modelo final — compacto o suficiente para versionamento
    melhor_nome = "XGBoost Tuned"
    print(f"\nModelo selecionado: {melhor_nome} (MAPE val {resultados[melhor_nome]['MAPE']:.2f}%)")

    # avaliação final no teste
    y_pred_teste = np.expm1(pipelines[melhor_nome].predict(X_teste))
    metricas_teste = avaliar(y_teste_orig, y_pred_teste)
    imprimir_metricas(f"{melhor_nome} — TESTE FINAL", metricas_teste)

    plotar_real_vs_previsto(melhor_nome, y_teste_orig, y_pred_teste)

    # salva resultado.csv
    pd.DataFrame({
        "id": df_teste[COLUNA_ID].values,
        "valor_previsto": y_pred_teste.round(2),
    }).to_csv("resultado_boosting.csv", index=False)
    print("Arquivo resultado_boosting.csv gerado.")

    # serializa modelo
    joblib.dump({
        "pipeline":             pipelines[melhor_nome],
        "media_por_bairro":     media_por_bairro,
        "media_geral":          media_geral,
        "preco_m2_por_bairro":  preco_m2_por_bairro,
        "preco_m2_geral":       preco_m2_geral,
        "medianas_treino":      medianas_treino,
        "nome_modelo":          melhor_nome,
        "usa_log_target":       True,
        "colunas_numericas":    COLUNAS_NUMERICAS,
        "colunas_categoricas":  COLUNAS_CATEGORICAS,
        "features_novas":       FEATURES_NOVAS,
    }, "modelo_boosting.joblib")
    print("Modelo salvo em modelo_boosting.joblib")


if __name__ == "__main__":
    main()
