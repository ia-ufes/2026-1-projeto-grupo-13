
---

# Projeto Final - Inteligência Artificial 2026/2

**Tema: Predição de Preço de Venda de Imóveis na Grande Vitória**

Este repositório contém a solução completa de aprendizado de máquina para prever valores de venda de imóveis na região da Grande Vitória (ES), desenvolvida como projeto final da disciplina de Inteligência Artificial da UFES.

## Contribuições dos Integrantes

* **Kaio Nascimento Lima**: Responsável pela produção do vídeo de apresentação (pitch técnico), escrita do relatório final e condução das revisões críticas e ajustes finais no código-fonte.
* **Miguel Zon Murad**: Responsável pela análise exploratória, desenvolvimento do scraper para ZAP Imóveis e tratamento/limpeza do dataset, treinamento/otimização do modelo XGBoost.
* **Ricardo Modenese Ramalho**: Responsável pela engenharia de atributos, construção dos pipelines de pré-processamento, desenvolvimento do scraper para OLX.

## Estrutura do Repositório

* `coleta_olx.py`, `coleta_zapimoveis.py` e `merge_datasets.py`: Scripts de aquisição e integração dos dados.
* `modelo_boosting.joblib`: Modelo treinado pronto para inferência.
* `inferencia.py`: Script autossuficiente para gerar predições.
* `Relatorio_Tecnico.pdf`: Documentação técnica completa do projeto.
* `requirements.txt`: Dependências necessárias.

## Instruções de Execução

Para executar a solução  instale as dependências:

```bash
pip install -r requirements.txt
python inferencia.py

```

## Dicionário de Atributos (`entrada.csv`)

O script `inferencia.py` processa automaticamente as amostras fornecidas no arquivo `entrada.csv`. Abaixo, a descrição dos atributos necessários:

* **id**: identificação única da amostra;
* **area_m2**: área total em m² do imóvel;
* **quartos**: número de quartos do imóvel;
* **banheiros**: número de banheiros do imóvel;
* **suites**: número de suítes do imóvel (campo opcional);
* **vagas_garagem**: número de vagas de garagem do imóvel (campo opcional);
* **tipo_imovel**: categoria do imóvel (ex: apartamento, casa, cobertura);
* **bairro**: nome do bairro de localização;
* **cidade**: município de localização (Vitória, Vila Velha, Serra, Cariacica, Viana, Guarapari, Fundão).

> **Nota:** O script `inferencia.py` é autosuficiente. Ele realiza automaticamente o pré-processamento, trata dados faltantes, aplica as codificações (como o *target encoding* de bairros) e gera o arquivo `resultado.csv` sem necessidade de intervenção manual adicional.
> 
>