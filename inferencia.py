import pandas as pd
import numpy as np
import joblib
import sys
from pathlib import Path

ARQUIVO_ENTRADA  = "entrada.csv"
ARQUIVO_SAIDA    = "resultado.csv"
ARQUIVO_MODELO   = "modelo_boosting.joblib"

COLUNAS_NUMERICAS   = ["area_m2", "quartos", "banheiros", "suites", "vagas_garagem"]
COLUNAS_CATEGORICAS = ["tipo_imovel", "cidade"]
COLUNA_BAIRRO       = "bairro"


def carregar_modelo(caminho: str) -> dict:
    if not Path(caminho).exists():
        print(f"Erro: arquivo de modelo '{caminho}' não encontrado.")
        sys.exit(1)
    return joblib.load(caminho)


def carregar_entrada(caminho: str) -> pd.DataFrame:
    if not Path(caminho).exists():
        print(f"Erro: arquivo de entrada '{caminho}' não encontrado.")
        sys.exit(1)
    return pd.read_csv(caminho)


def preprocessar(df: pd.DataFrame, pacote: dict) -> pd.DataFrame:
    df = df.copy()

    # dados faltantes
    # numé[ericos: usa medianas do treino para ser consistente com o treinamento
    medianas = pacote.get("medianas_treino", {})
    for col in COLUNAS_NUMERICAS:
        mediana = medianas.get(col, 0)
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(mediana)
        else:
            df[col] = mediana

    # categoricos: preenche com "desconhecido"
    for col in COLUNAS_CATEGORICAS + [COLUNA_BAIRRO]:
        if col in df.columns:
            df[col] = df[col].fillna("desconhecido").astype(str)
        else:
            df[col] = "desconhecido"

    # target encoding do bairro
    # usa as medias calculadas no treino (bairros desconhecidos recebem a media geral)
    media_por_bairro    = pacote["media_por_bairro"]
    media_geral         = pacote["media_geral"]
    preco_m2_por_bairro = pacote["preco_m2_por_bairro"]
    preco_m2_geral      = pacote["preco_m2_geral"]

    df["bairro_encoded"]  = df[COLUNA_BAIRRO].map(media_por_bairro).fillna(media_geral)
    df["preco_m2_bairro"] = df[COLUNA_BAIRRO].map(preco_m2_por_bairro).fillna(preco_m2_geral)

    # features derivadas
    df["log_area"]             = np.log1p(df["area_m2"])
    df["area_por_quarto"]      = df["area_m2"] / df["quartos"].replace(0, 1)
    df["total_comodos"]        = df["quartos"] + df["banheiros"]
    df["banheiros_por_quarto"] = df["banheiros"] / df["quartos"].replace(0, 1)
    df["vagas_por_quarto"]     = df["vagas_garagem"] / df["quartos"].replace(0, 1)

    return df


def main():
    pacote = carregar_modelo(ARQUIVO_MODELO)
    pipeline = pacote["pipeline"]
    usa_log  = pacote.get("usa_log_target", False)

    df_entrada = carregar_entrada(ARQUIVO_ENTRADA)

    if "id" not in df_entrada.columns:
        print("Erro: coluna 'id' não encontrada em entrada.csv.")
        sys.exit(1)

    ids = df_entrada["id"]
    df  = preprocessar(df_entrada, pacote)

    features_novas  = pacote.get("features_novas", [])
    colunas_modelo  = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS + ["bairro_encoded"] + features_novas

    # garante que todas as colunas existam (preenche ausentes com 0/"desconhecido")
    for col in colunas_modelo:
        if col not in df.columns:
            df[col] = 0

    X = df[colunas_modelo]

    predicoes = pipeline.predict(X)
    if usa_log:
        predicoes = np.expm1(predicoes)

    predicoes = np.maximum(predicoes, 0).round(2)

    resultado = pd.DataFrame({"id": ids, "valor_previsto": predicoes})
    resultado.to_csv(ARQUIVO_SAIDA, index=False)

    print(f"Inferência concluída: {len(resultado)} amostras → {ARQUIVO_SAIDA}")
    print(resultado.to_string(index=False))


if __name__ == "__main__":
    main()
