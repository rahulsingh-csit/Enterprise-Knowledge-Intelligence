# Enterprise Knowledge Intelligence

A portfolio-ready AI and data analytics workspace for document retrieval, structured data analytics and controlled agent orchestration. The included insurance scenario is entirely synthetic and is **not affiliated with Assurant**.

## Features

- **Document assistant:** PDF, DOCX, TXT and Markdown ingestion; Gemini embeddings + in-memory FAISS; hybrid lexical/semantic retrieval with reciprocal rank fusion; cited answers; follow-up question rewriting and bounded session memory.
- **Data analytics:** CSV, XLSX and XLS upload, pandas cleaning, missing-value and duplicate reporting, statistical profiling, natural-language-to-SQL planning, read-only SQLite execution, Plotly charts, CSV exports, SQL editor and sample queries.
- **Agent workflow:** LangGraph router, document retrieval node, analytics node and evidence assembly node. Routes to documents, analytics, or both; combined mode can use retrieved policy thresholds to plan SQL and summarize actual computed results.
- **Evaluation:** retrieval hit@3, known-answer SQL correctness, latency, optional Gemini answer reference-phrase and citation-index checks, CSV export.
- **Engineering:** bounded upload/query sizes, no arbitrary Python execution or pickle deserialization, per-session resources, API-key environment configuration, automated tests, Dockerfile and GitHub Actions CI.

## UI refresh and theme switching

This version adds a responsive overview, color-coded metric cards, direct workspace navigation,
themed charts, and custom native light/dark palettes. It preserves the existing backend, dataset,
document and agent features.

**Upgrade an existing working installation:** copy `app.py`, `src/ui.py`, the `assets/` folder,
`.streamlit/config.toml` and `requirements.txt` into the corresponding locations in your project.
The whole ZIP can also be extracted over the existing folder if you choose. Do not replace
your private `.env` or virtual environment; neither is included here.

```powershell
python -m pip install "streamlit>=1.51,<2"
python -m streamlit run app.py
```

Streamlit 1.51+ is required for simultaneous custom light and dark themes.
Open the app's three-dot menu in the upper-right → Settings → Theme and select Light, Dark, or System.
The menu is the native theme switch (not a custom CSS-only simulation), so tables, widgets,
charts and the sidebar receive the active native theme. The sidebar includes a reminder.
Restart the server after replacing the configuration file.

The mobile layout stacks cards and Streamlit columns, adapts spacing, and keeps wide dataset
tables scrollable. For best results, use a current Chromium/Firefox/Safari browser.
Responsive layout rules and theme configuration were checked statically; the live Streamlit UI,
mobile rendering and theme switching must be confirmed on the target computer because Streamlit
and a working Chromium executable were unavailable in the build environment.

## Quick start on Windows (PowerShell, Python 3.11 recommended)

Extract this ZIP into an empty folder. Open the folder containing `app.py` in VS Code.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If activation is blocked, use `.\.venv\Scripts\python.exe` instead of `python` in all commands; no need to change PowerShell security settings.

For the Gemini features, obtain your own key from https://aistudio.google.com/ and edit the local `.env`:

```env
GOOGLE_API_KEY=your_new_key
CHAT_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=models/gemini-embedding-001
```

Model IDs are configurable because provider availability may change by account and region. The chat model retains the one reported working in your previous version. If a provider reports a model error, use an available model for your account. Never share your key or commit `.env`.

Run:

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501.

### Demo walkthrough (no Gemini key required for manual analytics and local retrieval)

1. Click **Load insurance demo** in the sidebar.
2. Choose **Data Analytics** in the sidebar, use **SQL editor**, select **Average claim amount**, and run the query. Expected: INR 50,500.
3. Select **Total claims by region**. Expected top region: North, INR 170,000. Select **Monthly claim trend** and choose a line chart.
4. Upload your own CSV/XLSX/XLS on the **Data Analytics** page, not on the **Document Assistant** page. The demo file itself is `data/sample_claims.csv`.
5. Choose **Document Assistant** and ask about the manual review threshold: offline mode displays retrieved passages, not an LLM-generated answer. To test Gemini, enable AI, upload the files in `data/sample_docs/`, and click **Index documents**.
6. In Gemini mode, ask “What is the claims review policy?” then “What is its threshold?” The search question and cited excerpts are visible for verification.
7. In **Data Analytics → Natural-language AI**, ask “What is the average claim amount?” or “Rank regions by total claim amount.” Inspect the generated SQL and table before trusting the interpretation.
8. In **AI Workflow**, choose both or auto, and ask “What is the policy threshold for manual review, and which claims in the dataset exceed it?” Expect a document answer citing INR 50,000, a SQL result containing four claim IDs (104, 105, 107, 109) if the model generates the correct query, and a combined summary.
9. In **Evaluation**, run the benchmark. With AI enabled, optionally run generated-answer checks.

### Architecture

```text
Document Assistant
  Upload -> text extraction -> chunking -> Gemini embeddings / FAISS
                                 + lexical retrieval -> rank fusion
  Question + chat history -> rewrite -> retrieval -> Gemini -> cited answer

Data Analytics
  CSV/Excel -> pandas cleaning/schema -> Gemini SQL planner
             -> in-memory SQLite (read-only authorization + timeout)
             -> result table -> Plotly / CSV export

LangGraph
  START -> router -> documents -> analytics (only for combined route)
               |         |              |
               +--> analytics           |
                         +--------------+--> compose -> END
```

## Repository structure

```text
app.py                         Streamlit interface
src/config.py                  Environment settings
src/ui.py                      Reusable UI markup (escaped values)
assets/styles.css              Responsive, theme-aware styling
src/ai.py                      Gemini calls, response text and JSON parsing
src/document_loader.py         Document extraction
src/vector_store.py            Hybrid FAISS/lexical retrieval
src/rag.py                     Conversational RAG
src/analytics_agent.py         pandas and read-only SQL
src/workflow.py                LangGraph workflow
src/demo.py                    Synthetic fixture loader and SQL examples
src/evaluation.py              Reproducible benchmark and optional model checks
data/sample_claims.csv         10 fictional insurance claims
data/sample_docs/              Fictional policy and other documents
tests/test_project.py          Automated unit and integration tests
tests/test_ui.py               Theme, markup and optional Streamlit UI smoke tests
evaluate.py                    CLI evaluation
requirements.txt               Dependencies
.env.example                   Placeholder only (no API key)
.streamlit/config.toml         Streamlit settings
.github/workflows/ci.yml       Automated GitHub tests
Dockerfile                     Container run configuration
```

## Tests and evaluation

```powershell
python -m unittest discover -s tests -v
python evaluate.py
python evaluate.py --ai
```

The last command uses Gemini embeddings and may consume quota. The deterministic benchmark uses 4 retrieval phrase checks and 6 SQL known-answer checks. It is intentionally small and should not be represented as production accuracy or formal RAGAS scores. Optional generated-answer checks measure reference phrase coverage and validity of citation indices, not semantic faithfulness, fairness or bias.

Build-time verification in the provided execution environment: 27 tests passed, 2 integration tests skipped (LangGraph and Streamlit/Plotly unavailable); all 10 offline benchmark cases passed. Python syntax checks passed. Live Gemini calls, actual Streamlit UI rendering, deployment, Docker build and full LangGraph execution have not been verified here because packages/API access were unavailable. GitHub CI will run the complete suite after dependency installation.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload the **contents** of the extracted folder (not the ZIP file). Keep hidden config files such as `.gitignore` and `.streamlit/config.toml`, but never upload `.env`, virtual environments, API keys, private documents or FAISS/pickle files.
2. Ensure `app.py` and `requirements.txt` are at the repository root.
3. Sign in to https://share.streamlit.io/ with GitHub and create an app from the repository. Choose `app.py` as the entry point and Python 3.11 if available.
4. In the app's Secrets settings, paste the following TOML using your own key:
```toml
GOOGLE_API_KEY = "your_new_key"
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "models/gemini-embedding-001"
```
5. Deploy, open the app, and repeat the demo walkthrough. Without secrets, manual SQL and keyword retrieval still work.

You can also run with Docker:

```powershell
docker build -t knowledge-intelligence .
docker run --rm -p 8501:8501 --env-file .env knowledge-intelligence
```

## Privacy and limitations

- If an earlier ZIP included `.env`, rotate/revoke its API key and remove the file from any public repository/history. This update excludes the original .env, .git, venv and saved FAISS indexes.
- AI mode sends document text to Google for embeddings and relevant text/questions to Google for generation. SQL planning sends column schema and questions (not full CSV rows); combined AI summaries can send up to 20 rows of computed output. Only upload synthetic or authorized data. Never use confidential data in a public demo.
- The SQL engine uses an in-memory database with query-only authorization, a function allowlist, execution deadline and bounded output. The model cannot execute arbitrary code. It can still produce incorrect but syntactically valid analysis; review the query and result.
- No authentication or durable storage is implemented. Data and conversations live only in the Streamlit session; refresh/restart may require re-uploading. Never share a publicly deployed server key without access restrictions, rate limiting and budget controls.
- Offline lexical retrieval is a fallback, not equivalent to semantic RAG. Scanned PDFs need OCR, Excel uses the first sheet, and chart selection is limited to basic visualizations.
- This is a portfolio-grade prototype, not a production insurance claims, fraud or compliance decision system. For production add auth, tenant isolation, durable encrypted stores, observability, human evaluation, PII controls and model governance.

## Resume wording (after verifying features locally)

**Enterprise Knowledge Intelligence | Python, SQL, Gemini, LangChain, LangGraph, FAISS, Pandas, Plotly, Streamlit**

- Built a conversational RAG assistant with hybrid retrieval, source citations and context-aware question rewriting.
- Developed natural-language-to-SQL analytics supporting CSV/Excel ingestion, pandas profiling, read-only SQL execution and interactive business dashboards.
- Orchestrated document retrieval and analytics through a bounded LangGraph workflow and implemented reproducible evaluation and CI tests.

Report benchmark results with the exact test size and method, not a made-up production accuracy metric.
