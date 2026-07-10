import requests
import pandas as pd
import time
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Cidades da Grande Vitória
CIDADES = ["Vitória", "Vila Velha", "Serra", "Cariacica", "Viana", "Guarapari", "Fundão"]

API_URL = "https://glue-api.zapimoveis.com.br/v2/listings"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "x-domain": "www.zapimoveis.com.br",
    "Origin": "https://www.zapimoveis.com.br",
    "Referer": "https://www.zapimoveis.com.br/",
}

PAGE_SIZE = 24
MAX_PAGES_POR_CIDADE = 20  # aumentar para coletar mais (cada página = 24 imóveis)
DELAY_ENTRE_REQUISICOES = 2  # segundos

PORTAIS = ["ZAP", "VIVAREAL"]
TIPOS_RESIDENCIAIS = {"APARTMENT", "HOME", "PENTHOUSE", "FLAT"}


def buscar_pagina(cidade: str, offset: int, portal: str = "ZAP") -> dict | None:
    params = {
        "user": "toby-frontend",
        "portal": portal,
        "business": "SALE",
        "categoryPage": "RESULT",
        "listingType": "USED",
        "addressCity": cidade,
        "addressState": "Espírito Santo",
        "size": PAGE_SIZE,
        "from": offset,
    }
    try:
        resp = requests.get(API_URL, headers=HEADERS, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.HTTPError as e:
        logging.warning(f"HTTP {e.response.status_code} em {cidade} offset={offset}")
    except Exception as e:
        logging.warning(f"Erro em {cidade} offset={offset}: {e}")
    return None


def extrair_imovel(listing: dict) -> dict | None:
    try:
        l = listing.get("listing", {})

        preco = None
        for p in l.get("pricingInfos", []):
            if p.get("businessType") == "SALE":
                preco = p.get("price")
                break

        if not preco:
            return None

        tipo = l.get("unitTypes", [None])[0] or l.get("propertyType", None)
        if tipo not in TIPOS_RESIDENCIAIS:
            return None

        area = None
        areas = l.get("usableAreas", [])
        if areas and areas[0]:
            area = areas[0]

        quartos = None
        q = l.get("bedrooms", [])
        if q:
            quartos = q[0]

        banheiros = None
        b = l.get("bathrooms", [])
        if b:
            banheiros = b[0]

        suites = None
        s = l.get("suites", [])
        if s:
            suites = s[0]

        vagas = l.get("parkingSpaces", None)

        endereco = listing.get("link", {}).get("data", {})
        bairro = l.get("address", {}).get("neighborhood", None)
        cidade = l.get("address", {}).get("city", None)

        # fallback para endereço via link
        if not bairro:
            bairro = endereco.get("neighborhood", None)
        if not cidade:
            cidade = endereco.get("city", None)

        return {
            "preco": preco,
            "area_m2": area,
            "quartos": quartos,
            "banheiros": banheiros,
            "suites": suites,
            "vagas_garagem": vagas,
            "tipo": tipo,
            "bairro": bairro,
            "cidade": cidade,
            "id_anuncio": l.get("id"),
        }
    except Exception as e:
        logging.debug(f"Erro ao extrair imóvel: {e}")
        return None


def coletar_cidade(cidade: str, portal: str) -> list[dict]:
    registros = []
    logging.info(f"Iniciando coleta: {cidade} [{portal}]")

    for pagina in range(MAX_PAGES_POR_CIDADE):
        offset = pagina * PAGE_SIZE
        dados = buscar_pagina(cidade, offset, portal)

        if not dados:
            break

        try:
            listings = dados["search"]["result"]["listings"]
        except (KeyError, TypeError):
            logging.warning(f"Estrutura inesperada em {cidade} offset={offset}")
            break

        if not listings:
            logging.info(f"{cidade} [{portal}]: sem mais resultados na página {pagina + 1}")
            break

        novos = 0
        for item in listings:
            imovel = extrair_imovel(item)
            if imovel:
                registros.append(imovel)
                novos += 1

        logging.info(f"{cidade} [{portal}] | página {pagina + 1} | {novos} imóveis extraídos")

        time.sleep(DELAY_ENTRE_REQUISICOES)

    logging.info(f"{cidade} [{portal}]: total de {len(registros)} imóveis coletados")
    return registros


def main():
    output_dir = Path(__file__).parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "imoveis_venda.csv"

    todos = []
    for portal in PORTAIS:
        for cidade in CIDADES:
            registros = coletar_cidade(cidade, portal)
            todos.extend(registros)
            pd.DataFrame(todos).drop_duplicates(subset="id_anuncio").to_csv(
                output_path, index=False
            )
            logging.info(f"Progresso salvo: {len(pd.DataFrame(todos).drop_duplicates(subset='id_anuncio'))} registros únicos")
            time.sleep(3)

    df = pd.DataFrame(todos).drop_duplicates(subset="id_anuncio")
    df.to_csv(output_path, index=False)
    logging.info(f"Coleta finalizada: {len(df)} imóveis em {output_path}")
    print(df.head())
    print(f"\nTotal: {len(df)} imóveis | Colunas: {list(df.columns)}")


if __name__ == "__main__":
    main()
