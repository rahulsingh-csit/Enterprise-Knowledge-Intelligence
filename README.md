# Enterprise Knowledge Intelligence (RAG + AI Assistant)

A portfolio project demonstrating document ingestion, semantic retrieval, grounded LLM answers, source references and a basic retrieval evaluation workflow.

## Features
- Upload PDF, DOCX, TXT and Markdown documents.
- Extract text and split it into overlapping chunks.
- Generate Gemini embeddings and store vectors in FAISS.
- Retrieve relevant chunks and generate grounded Gemini answers.
- Display source filenames, page/section metadata and retrieved excerpts.
- Save/reload a local FAISS index.
- Run a simple retrieval smoke test.

## Architecture
`Documents -> Loaders -> Text Splitter -> Gemini Embeddings -> FAISS`
`Question -> Similarity Search -> Retrieved Context -> Gemini -> Answer + Sources`

## Requirements
- Python 3.10+ (Python 3.11 recommended)
- Gemini API key from Google AI Studio
- Internet access for Gemini API calls

## Setup on Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
Open `.env` and add your key:
```env
GOOGLE_API_KEY=your_actual_key
CHAT_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=models/gemini-embedding-001
```

## Run locally
```powershell
streamlit run app.py
```
Open the local URL printed in the terminal (usually https://enterprise-knowledge-intelligence-dnyspiwpgmsxbfbrjjnmz7.streamlit.app/). Upload documents, click **Process documents**, then ask questions.

## Retrieval smoke test
After indexing documents:
```powershell
python evaluate.py
```
Customize `tests/evaluation_questions.json` with questions and expected keywords from your own documents. This is a basic smoke test, not a formal RAG evaluation benchmark.

## Deploy on Streamlit Community Cloud
1. Push the repository to GitHub. Never commit `.env`, API keys, private documents or the local FAISS index.
2. Create an app at https://share.streamlit.io/ and select this repository, branch and `app.py`.
3. Add the following in the app's Secrets settings:
```toml
GOOGLE_API_KEY = "your_actual_key"
CHAT_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHUNK_SIZE = "1000"
CHUNK_OVERLAP = "150"
TOP_K = "4"
```
4. Deploy, then upload and process documents in the hosted app.

**Persistence note:** Streamlit Community Cloud local files are not durable across all restarts/redeployments. The FAISS index may need to be rebuilt. For persistent production use, move the index to durable object storage or a managed vector database.

## Suggested GitHub description
A document intelligence assistant using RAG, Gemini embeddings, FAISS and Streamlit. Upload business documents, retrieve relevant context, and receive grounded answers with source references.

## Limitations and next improvements
- This is a learning/portfolio prototype, not a production insurance decision system.
- Add authentication, file-size limits, audit logging, access controls and persistent storage before handling sensitive data.
- Build a human-reviewed evaluation dataset and measure Recall@K, answer faithfulness, relevance, latency and cost.
- Add a structured-data module for CSV/PostgreSQL analytics and a controlled tool-using agent as a future extension.
- Keep API keys in environment variables or deployment secrets; never hard-code them.
