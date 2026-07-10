import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
 
ARQUIVO_DATASET = "dataset_completo.csv"
 
COLUNA_TARGET = "preco"
COLUNA_ID = "id_imovel"
COLUNAS_NUMERICAS = ["area_m2", "quartos", "banheiros", "suites", "vagas_garagem"]
COLUNAS_CATEGORICAS_BAIXA_CARD = ["tipo_imovel", "cidade"]
COLUNA_BAIRRO = "bairro"
 
RANDOM_STATE = 42
 
def carregar_dataset(caminho):
    df = pd.read_csv(caminho)
 
    linhas_antes = len(df)
    df = df.dropna(subset=[COLUNA_TARGET, "area_m2"])
 
    # Remove preços/áreas absurdos
    df = df[(df[COLUNA_TARGET] > 10000) & (df[COLUNA_TARGET] < 20_000_000)]
    df = df[(df["area_m2"] > 10) & (df["area_m2"] < 2000)]
 
    # Preenche nulos nas demais colunas numéricas com a mediana
    for col in COLUNAS_NUMERICAS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
 
    # Preenche categóricas ausentes com "desconhecido"
    for col in COLUNAS_CATEGORICAS_BAIXA_CARD + [COLUNA_BAIRRO]:
        if col in df.columns:
            df[col] = df[col].fillna("desconhecido")
 
    print(f"Dataset carregado: {linhas_antes} linhas -> {len(df)} linhas após limpeza")
    return df
 
def aplicar_target_encoding_bairro(df_treino, df_val, df_teste):
    """
    Substitui cada bairro pela média de preço observada no TREINO.
    Retorna o mapeamento de médias por bairro e a média geral
    """
    media_geral = df_treino[COLUNA_TARGET].mean()
    media_por_bairro = df_treino.groupby(COLUNA_BAIRRO)[COLUNA_TARGET].mean()
 
    for df in (df_treino, df_val, df_teste):
        df["bairro_encoded"] = df[COLUNA_BAIRRO].map(media_por_bairro)
        # Bairros que não apareceram no treino (raros na validação/teste)
        # recebem a média geral, em vez de ficar nulo
        df["bairro_encoded"] = df["bairro_encoded"].fillna(media_geral)
 
    return df_treino, df_val, df_teste, media_por_bairro, media_geral
 
def montar_preprocessador():
    """
    ColumnTransformer aplica transformações diferentes por tipo de coluna:
    - Numéricas: padronização (StandardScaler) - necessária para Regressão
      Linear; não atrapalha as árvores, então usamos para todas por simplicidade.
    - Categóricas de baixa cardinalidade: One-Hot Encoding.
    - bairro_encoded: já é numérico (resultado do target encoding), então
      não precisa de encoding adicional, só entra como está no ColumnTransformer.
    """
    colunas_numericas_finais = COLUNAS_NUMERICAS + ["bairro_encoded"]
 
    preprocessador = ColumnTransformer(transformers=[
        ("num", StandardScaler(), colunas_numericas_finais),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLUNAS_CATEGORICAS_BAIXA_CARD),
    ])
    return preprocessador
 
def avaliar(y_real, y_previsto):
    mae = mean_absolute_error(y_real, y_previsto)
    rmse = np.sqrt(mean_squared_error(y_real, y_previsto))
    r2 = r2_score(y_real, y_previsto)
    # MAPE: erro percentual médio
    mape = np.mean(np.abs((y_real - y_previsto) / y_real)) * 100
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}
 
 
def treinar_modelo(X_treino, y_treino, X_val, y_val, preprocessador):
    """
    Treina o Random Forest, que se mostrou o melhor modelo em testes
    anteriores (comparado com Regressão Linear e Gradient Boosting
    """
    pipeline = Pipeline(steps=[
        ("preprocessador", preprocessador),
        ("modelo", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X_treino, y_treino)
 
    y_pred_val = pipeline.predict(X_val)
    metricas = avaliar(y_val, y_pred_val)
 
    print("Validação do modelo:")
    print(f"  Erro Médio Absoluto:  R$ {metricas['MAE']:,.2f}")
    print(f"  Erro Percentual Médio: {metricas['MAPE']:.2f}%")
    print(f"  Raiz do Erro Quadrático: R$ {metricas['RMSE']:,.2f}")
    print(f"  Eficácia do modelo: {metricas['R2'] * 100:.2f}%")
    print()
 
    return pipeline
 
def plotar_grafico_treinamento(y_real, y_previsto, nome_modelo):
    plt.figure(figsize=(8, 8))
    plt.scatter(y_real, y_previsto, alpha=0.4, s=20, color="#2E86AB")
 
    valor_min = min(y_real.min(), y_previsto.min())
    valor_max = max(y_real.max(), y_previsto.max())
    plt.plot([valor_min, valor_max], [valor_min, valor_max], color="red", linestyle="--", label="Previsão perfeita")
 
    plt.xlabel("Valor Real (R$)")
    plt.ylabel("Valor Previsto (R$)")
    plt.title(f"Desempenho do Modelo - {nome_modelo}\n(Conjunto de Teste: Real vs. Previsto)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("grafico_treinamento.png", dpi=150)
    print("Gráfico de desempenho salvo em grafico_treinamento.png")
 
def main():
    df = carregar_dataset(ARQUIVO_DATASET)
 
    colunas_features = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS_BAIXA_CARD + [COLUNA_BAIRRO]
    df = df[[COLUNA_ID] + colunas_features + [COLUNA_TARGET]].copy()
 
    # 70% treino / 15% validação / 15% teste
    df_treino, df_resto = train_test_split(df, test_size=0.30, random_state=RANDOM_STATE)
    df_val, df_teste = train_test_split(df_resto, test_size=0.50, random_state=RANDOM_STATE)
 
    print(f"Treino: {len(df_treino)} | Validação: {len(df_val)} | Teste: {len(df_teste)}\n")
 
    # Target encoding do bairro
    df_treino, df_val, df_teste, media_por_bairro, media_geral = aplicar_target_encoding_bairro(
        df_treino, df_val, df_teste
    )
 
    colunas_finais = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS_BAIXA_CARD + ["bairro_encoded"]
    X_treino, y_treino = df_treino[colunas_finais], df_treino[COLUNA_TARGET]
    X_val, y_val = df_val[colunas_finais], df_val[COLUNA_TARGET]
    X_teste, y_teste = df_teste[colunas_finais], df_teste[COLUNA_TARGET]
 
    # Treinar o modelo
    preprocessador = montar_preprocessador()
    pipeline = treinar_modelo(X_treino, y_treino, X_val, y_val, preprocessador)
 
    # Avaliação final no conjunto de TESTE
    y_pred_teste = pipeline.predict(X_teste)
    metricas_teste = avaliar(y_teste, y_pred_teste)
 
    print("Resultado final (teste):")
    print(f"  Erro Médio Absoluto:  R$ {metricas_teste['MAE']:,.2f}")
    print(f"  Erro Percentual Médio: {metricas_teste['MAPE']:.2f}%")
    print(f"  Raiz do Erro Quadrático: R$ {metricas_teste['RMSE']:,.2f}")
    print(f"  Eficácia do modelo: {metricas_teste['R2'] * 100:.2f}%")
 
    # Gráfico de desempenho do treinamento (real vs previsto)
    plotar_grafico_treinamento(y_teste, y_pred_teste, "Random Forest")
 
    # Gera resultado.csv com as previsões do conjunto de teste
    df_saida = pd.DataFrame({
        "id": df_teste[COLUNA_ID].values,
        "valor_previsto": y_pred_teste.round(2),
    })
    df_saida.to_csv("resultado.csv", index=False)
    print("Arquivo resultado.csv gerado.")
 
    # Disponibilização para inferência
    pacote_modelo = {
        "pipeline": pipeline,
        "media_por_bairro": media_por_bairro,
        "media_geral": media_geral,
        "nome_modelo": "Random Forest",
        "colunas_numericas": COLUNAS_NUMERICAS,
        "colunas_categoricas": COLUNAS_CATEGORICAS_BAIXA_CARD,
    }
    joblib.dump(pacote_modelo, "modelo_precificacao.joblib")
    print("Modelo salvo em modelo_precificacao.joblib (pronto para inferência)")
 
 
if __name__ == "__main__":
    main()