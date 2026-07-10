import pandas as pd
import ast
from pathlib import Path

#  caminhos
REPO = Path(__file__).parent
OLX_PATH = REPO / "dataset_olx_imoveis.csv"
ZAP_PATH = REPO / "dataset_zap_imoveis.csv"
OUT_PATH = REPO / "dataset_completo.csv"

# mapa de tipo para padrão comum
TIPO_MAP_ZAP = {
    "APARTMENT": "apartamento",
    "HOME":      "casa",
    "PENTHOUSE": "cobertura",
    "FLAT":      "flat",
}


def processar_zap(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # vagas_garagem está como string "[2]" — extrai o inteiro
    def parse_vagas(v):
        try:
            parsed = ast.literal_eval(str(v))
            return parsed[0] if isinstance(parsed, list) and parsed else None
        except Exception:
            return None

    df["vagas_garagem"] = df["vagas_garagem"].apply(parse_vagas)

    # normaliza tipo
    df["tipo_imovel"] = df["tipo"].map(TIPO_MAP_ZAP)

    df = df.rename(columns={"id_anuncio": "id_imovel"})
    df["id_imovel"] = "zap_" + df["id_imovel"].astype(str)
    df["fonte"] = "zapimoveis"

    return df[["id_imovel", "preco", "area_m2", "quartos", "banheiros",
               "suites", "vagas_garagem", "tipo_imovel", "bairro", "cidade", "fonte"]]


def processar_olx(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    df["id_imovel"] = "olx_" + df["id_imovel"].astype(str)
    df["fonte"] = "olx"
    df["suites"] = None  # OLX não tem suítes

    return df[["id_imovel", "preco", "area_m2", "quartos", "banheiros",
               "suites", "vagas_garagem", "tipo_imovel", "bairro", "cidade", "fonte"]]


def main():
    zap = processar_zap(ZAP_PATH)
    olx = processar_olx(OLX_PATH)

    print(f"ZAP/VivaReal: {len(zap)} registros")
    print(f"OLX:          {len(olx)} registros")

    df = pd.concat([zap, olx], ignore_index=True)

    # remove duplicatas óbvias entre plataformas (mesmo preço + área + bairro + quartos)
    antes = len(df)
    df = df.drop_duplicates(subset=["preco", "area_m2", "quartos", "bairro", "cidade"])
    print(f"Duplicatas removidas entre plataformas: {antes - len(df)}")

    # remove linhas sem preço ou área
    df = df.dropna(subset=["preco", "area_m2"])

    # remove tipos não residenciais
    df = df[~df["tipo_imovel"].isin(["outro", "terreno"])]

    print(f"\nDataset final: {len(df)} registros")
    print(f"Distribuição por fonte:\n{df['fonte'].value_counts().to_string()}")
    print(f"Distribuição por tipo:\n{df['tipo_imovel'].value_counts().to_string()}")
    print(f"\nDados faltantes:\n{df.isnull().sum().to_string()}")

    df.to_csv(OUT_PATH, index=False)
    print(f"\nSalvo em: {OUT_PATH}")


if __name__ == "__main__":
    main()
