import time
import random
import re
import csv
import os
import unicodedata
from urllib.parse import urljoin

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

CIDADES = {
    "vitoria": "https://www.olx.com.br/imoveis/venda/estado-es/norte-do-espirito-santo/vitoria",
    "vila-velha" : "https://www.olx.com.br/imoveis/venda/estado-es/norte-do-espirito-santo/vila-velha",
    "serra": "https://www.olx.com.br/imoveis/venda/estado-es/norte-do-espirito-santo/outras-cidades/serra",
    "cariacica": "https://www.olx.com.br/imoveis/venda/estado-es/norte-do-espirito-santo/outras-cidades/cariacica",
    "viana": "https://www.olx.com.br/imoveis/venda/estado-es/norte-do-espirito-santo/outras-cidades/viana",
    "guarapari": "https://www.olx.com.br/imoveis/venda/estado-es/norte-do-espirito-santo/guarapari-e-regiao",
    "fundao": "https://www.olx.com.br/imoveis/venda/estado-es/norte-do-espirito-santo/outras-cidades/fundao",
}
 
MAX_PAGINAS_POR_CIDADE = 50    
ARQUIVO_SAIDA = "dataset_olx_imoveis.csv"
DELAY_MIN, DELAY_MAX = 3.0, 5.0 
 
CAMPOS_CSV = [
    "id_imovel", "preco", "area_m2", "quartos", "banheiros", 
    "vagas_garagem", "tipo_imovel", "bairro", "cidade", "link"
]

def limpar_preco(texto):
    if not texto: return None
    numeros = re.sub(r"[^\d]", "", texto)
    return int(numeros) if numeros else None

def extrair_numero_proximo(texto, padrao_unidade):
    """
    Extrai o número que aparece IMEDIATAMENTE antes da palavra-chave/unidade,
    em vez de simplesmente pegar o primeiro número do texto inteiro.
    """
    match = re.search(rf"(\d+)\s*{padrao_unidade}", texto, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

def extrair_id_da_url(url):
    """
    Extrai os números finais da URL do anúncio que representam o ID.
    """
    match = re.search(r"-(\d+)$", url)
    if match:
        return match.group(1)
    match_vi = re.search(r"/vi/(\d+)", url)
    return match_vi.group(1) if match_vi else None

def normalizar_texto(texto):
    """
    Remove acentos e deixa em minúsculo, para comparar nomes de cidade de
    forma robusta (ex: 'Fundão' vs 'fundao' devem ser considerados iguais).
    """
    if not texto:
        return ""
    nfkd = unicodedata.normalize("NFKD", texto)
    sem_acento = "".join(c for c in nfkd if not unicodedata.combining(c))
    sem_hifen = sem_acento.replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", sem_hifen).lower().strip()

def salvar_linha_csv(dados, arquivo):
    escrever_cabecalho = not os.path.exists(arquivo)
    with open(arquivo, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CAMPOS_CSV)
        if escrever_cabecalho:
            writer.writeheader()
        writer.writerow(dados)

def extrair_dados_da_listagem(soup, cidade_busca):
    imoveis_coletados = []
    cards = soup.select("div[data-testid='listing-card'], section, div[class*='renderIfVisible']")
    
    for card in cards:
        a_tag = card.select_one("a[href*='/vi/'], a[href*='-']")
        if not a_tag:
            continue
            
        href = a_tag["href"]
        link_completo = href if href.startswith("http") else urljoin("https://es.olx.com.br", href)
        
        dados = {campo: None for campo in CAMPOS_CSV}
        dados["link"] = link_completo
        dados["id_imovel"] = extrair_id_da_url(link_completo)
        
        titulo_tag = card.select_one("h2, p[class*='title'], span[class*='title']")
        titulo_texto = titulo_tag.get_text(strip=True) if titulo_tag else ""
        
        for t in ["apartamento", "casa", "cobertura", "kitnet", "studio", "loft", "duplex"]:
            if t in titulo_texto.lower():
                dados["tipo_imovel"] = t
                break

        # Preço
        preco_tag = card.select_one("h3, p[class*='price'], span[class*='price']")
        if preco_tag:
            num = limpar_preco(preco_tag.get_text(strip=True))
            if num and num > 10000:
                dados["preco"] = num
            
        # Localização / Bairro
        loc_tag = card.select_one("p.olx-adcard__location, p[class*='location']")
        if loc_tag:
            texto_loc = loc_tag.get_text(strip=True)
            if "," in texto_loc:
                partes = texto_loc.split(",")
                cidade_card = partes[0].strip()
                bairro_bruto = partes[1].strip()
            else:
                padrao_cidade = rf"^{cidade_busca}[,\s-]+"
                bairro_bruto = re.sub(padrao_cidade, "", texto_loc, flags=re.IGNORECASE).strip()
            
            padrao_data = r'(hoje|ontem|há\s+\d+\s+\w+|\d{1,2}\s*de\s*\w+|\d{2}/\d{2})'
            bairro_limpo = re.split(padrao_data, bairro_bruto, flags=re.IGNORECASE)[0].strip()
            dados["bairro"] = bairro_limpo if bairro_limpo else None
        cidade_confere = (
            cidade_card is not None
            and normalizar_texto(cidade_card) == normalizar_texto(cidade_busca)
        )
        dados["cidade"] = cidade_card if cidade_card else cidade_busca.capitalize()
                
        # Características (m², quartos, vagas, banheiros)
        caracteristicas_itens = card.select("div[class*='specs'], ul[class*='specs'], list, span[class*='spec']")
        if not caracteristicas_itens:
            caracteristicas_itens = card.select("span, p, div")
            
        for item in caracteristicas_itens:
            texto = item.get_text(" ", strip=True).lower()
            label = item["aria-label"].lower() if item.has_attr("aria-label") else ""
            conteudo_busca = f"{texto} {label}"
 
            if dados["area_m2"] is None:
                num = extrair_numero_proximo(conteudo_busca, r"m²")
                if num and num < 500:
                    dados["area_m2"] = num
 
            if dados["quartos"] is None:
                num = extrair_numero_proximo(conteudo_busca, r"quartos?")
                if num and num < 10:
                    dados["quartos"] = num
 
            if dados["vagas_garagem"] is None:
                num = extrair_numero_proximo(conteudo_busca, r"(vagas?|garagem)")
                if num and num < 10:
                    dados["vagas_garagem"] = num
 
            if dados["banheiros"] is None:
                num = extrair_numero_proximo(conteudo_busca, r"banheiros?")
                if num and num < 10:
                    dados["banheiros"] = num
 
        if dados["area_m2"] is None:
            m2_tag = card.find(string=re.compile(r'\d+\s*m²'))
            if m2_tag:
                dados["area_m2"] = extrair_numero_proximo(m2_tag, r"m²")
                
        # Só salva quando tem esses itens
        if dados["preco"] and dados["area_m2"] and dados["quartos"] and cidade_confere:
            imoveis_coletados.append(dados)
            
    return imoveis_coletados

def coletar():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            locale="pt-BR",
        )
        page = context.new_page()

        for cidade, url_base in CIDADES.items():
            print(f"\n=== Coletando cidade: {cidade} ===")
 
            for pagina in range(1, MAX_PAGINAS_POR_CIDADE + 1):
                url_pagina = f"{url_base}?o={pagina}"
                print(f"Lendo Página {pagina}...")
 
                try:
                    page.goto(url_pagina, wait_until="domcontentloaded", timeout=45000)
                    page.wait_for_timeout(3000)
                    soup_listagem = BeautifulSoup(page.content(), "lxml")
                except Exception as e:
                    print(f"   [erro] Falha ao carregar a página {pagina}: {e}")
                    continue
                
                imoveis = extrair_dados_da_listagem(soup_listagem, cidade)
                
                if not imoveis:
                    print("   Nenhum card estruturado nesta página. Avançando...")
                    continue
                    
                for imovel in imoveis:
                    salvar_linha_csv(imovel, ARQUIVO_SAIDA)
                    print(f"  - ID: {imovel['id_imovel']} | Bairro: {imovel['bairro']} | R$ {imovel['preco']} | {imovel['area_m2']}m²")
                    
                time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
 
        browser.close()
    print(f"\nColeta concluída! Arquivo pronto para IA: {ARQUIVO_SAIDA}")
 
if __name__ == "__main__":
    coletar()