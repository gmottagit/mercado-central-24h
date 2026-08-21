# Mercado Central 24h — Chatbot RAG

Projeto desenvolvido como parte do **Challenge da formação ONE AI Tech**, com o objetivo de criar um assistente capaz de responder perguntas utilizando informações presentes em documentos PDF.

A aplicação utiliza a técnica de **RAG (Retrieval-Augmented Generation)** para buscar informações relevantes nos documentos antes de gerar uma resposta com um modelo de linguagem.


## Aplicação online

O chatbot está publicado na Oracle Cloud Infrastructure (OCI) e pode ser acessado pelo link abaixo:

**[Acessar o Mercado Central 24h](http://136.248.68.25:8501/)**


## Sobre o projeto

O cenário do Challenge simula o **Mercado Central 24h**. Os documentos utilizados como base de conhecimento foram fornecidos durante a formação ONE AI Tech:

* Regulamento Interno e Procedimentos Operacionais
* Manual de Fornecedores e Política de Compras
* Perguntas Frequentes (FAQ)
* Política de Atendimento, Trocas e Devoluções

O objetivo foi permitir que um usuário faça perguntas sobre esses materiais sem precisar procurar manualmente pelas informações em cada PDF.

## Como o RAG funciona

Quando o usuário envia uma pergunta, o sistema:

1. Extrai o texto dos PDFs com `pypdf`;
2. divide o conteúdo em trechos menores;
3. utiliza **TF-IDF**, através do `scikit-learn`, para encontrar os trechos mais relacionados à pergunta;
4. envia os trechos encontrados junto com a pergunta para o modelo de linguagem;
5. gera uma resposta utilizando apenas o contexto recuperado dos documentos.

Esse processo permite que o LLM consulte uma base de conhecimento específica antes de responder, reduzindo respostas que não estejam relacionadas ao conteúdo fornecido.

## Modelo de linguagem

A geração das respostas é feita utilizando o modelo `openai/gpt-oss-20b`, acessado através da Groq API.

A Groq é responsável pela execução do modelo, enquanto a etapa de recuperação das informações dos PDFs é realizada pela própria aplicação antes da chamada ao LLM.

## Tecnologias

* **Python**
* **Streamlit** — interface do chatbot
* **pypdf** — leitura e extração de texto dos PDFs
* **scikit-learn** — TF-IDF e busca por similaridade
* **Groq API** — acesso ao modelo de linguagem
* **Oracle Cloud Infrastructure (OCI)** — deploy da aplicação

## Executando o projeto

Clone o repositório e instale as dependências:

```bash
pip install -r requirements.txt
```

Configure sua própria chave da Groq:

```bash
export GROQ_API_KEY="sua_chave"
```

Depois execute:

```bash
streamlit run app.py
```

## Deploy

A aplicação também foi publicada em uma máquina virtual na **Oracle Cloud Infrastructure (OCI)**.

Na OCI, o chatbot foi configurado como um serviço persistente, permitindo que a aplicação continue em execução mesmo após o encerramento da conexão SSH com o servidor.

