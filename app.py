import glob
import os

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="Mercado Central 24h", page_icon="🛒")

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    st.error("A chave da Groq não está configurada no servidor.")
    st.stop()


def dividir_texto(texto, tamanho=1000, sobreposicao=150):
    partes = []
    inicio = 0

    while inicio < len(texto):
        fim = min(inicio + tamanho, len(texto))
        parte = texto[inicio:fim].strip()

        if parte:
            partes.append(parte)

        if fim == len(texto):
            break

        inicio += tamanho - sobreposicao

    return partes


@st.cache_resource
def carregar_base():
    arquivos_pdf = glob.glob("*.pdf")

    if not arquivos_pdf:
        raise FileNotFoundError("Nenhum PDF foi encontrado na pasta do projeto.")

    chunks = []

    for arquivo in arquivos_pdf:
        reader = PdfReader(arquivo)
        texto = ""

        for pagina in reader.pages:
            texto_pagina = pagina.extract_text()

            if texto_pagina:
                texto += texto_pagina + "\n"

        for parte in dividir_texto(texto):
            chunks.append({
                "texto": parte,
                "fonte": os.path.basename(arquivo)
            })

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2)
    )

    matriz = vectorizer.fit_transform(
        [chunk["texto"] for chunk in chunks]
    )

    return vectorizer, matriz, chunks


def responder_pergunta(pergunta):
    pergunta_normalizada = pergunta.lower().strip()

    saudacoes = ["oi", "olá", "ola", "bom dia", "boa tarde", "boa noite"]
    agradecimentos = ["obrigado", "obrigada", "valeu", "agradeço"]

    if pergunta_normalizada in saudacoes:
        return (
            "Olá! Como posso ajudar com informações sobre o Mercado Central 24h?",
            []
        )

    if pergunta_normalizada in agradecimentos:
        return (
            "Por nada! Se precisar de informações sobre o Mercado Central 24h, é só perguntar.",
            []
        )

    vectorizer, matriz, chunks = carregar_base()

    pergunta_vetorizada = vectorizer.transform([pergunta])
    pontuacoes = cosine_similarity(pergunta_vetorizada, matriz).flatten()

    melhores_indices = pontuacoes.argsort()[::-1][:3]

    if pontuacoes[melhores_indices[0]] < 0.02:
        return (
            "Não encontrei essa informação nos documentos do Mercado Central 24h.",
            []
        )

    trechos = [chunks[indice] for indice in melhores_indices]

    contexto = "\n\n".join(
        trecho["texto"]
        for trecho in trechos
    )

    prompt = f"""
Você é um assistente do Mercado Central 24h.

Responda usando somente o contexto fornecido.

Regras:
1. Não invente informações.
2. Não use conhecimento externo.
3. Se o contexto não responder à pergunta, escreva apenas: SEM_RESPOSTA
4. Responda de forma clara e direta.

Contexto:
{contexto}

Pergunta:
{pergunta}
"""

    cliente = Groq(
        api_key=API_KEY,
        timeout=45,
        max_retries=1
    )

    resposta = cliente.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=500
    )

    texto_resposta = resposta.choices[0].message.content.strip()

    if "SEM_RESPOSTA" in texto_resposta:
        return (
            "Não encontrei essa informação nos documentos do Mercado Central 24h.",
            []
        )

    fontes = sorted(set(
        trecho["fonte"]
        for trecho in trechos
    ))

    return texto_resposta, fontes


st.title("Assistente Mercado Central 24h")
st.write("Faça perguntas sobre as normas e procedimentos do mercado.")

pergunta = st.text_input(
    "Digite sua pergunta:",
    placeholder="Exemplo: Qual é o prazo para reclamar de um produto perecível?"
)

if st.button("Enviar"):
    if not pergunta.strip():
        st.warning("Digite uma pergunta.")

    else:
        with st.spinner("Buscando resposta..."):
            try:
                resposta, fontes = responder_pergunta(pergunta)

                st.subheader("Resposta")
                st.write(resposta)

                if fontes:
                    st.subheader("Fontes")

                    for fonte in fontes:
                        st.write(f"- {fonte}")

            except Exception as erro:
                st.error(f"Erro ao gerar resposta: {erro}")

