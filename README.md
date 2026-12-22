# Enterprise Knowledge Intelligence

**Conversational RAG • AI-powered data analytics • LangGraph agent orchestration**

Enterprise Knowledge Intelligence is an interactive AI and analytics workspace that brings unstructured documents and structured business data together. It helps users retrieve evidence from documents, explore spreadsheets, generate SQL from natural-language questions, visualize results, and combine policy evidence with data-driven insights.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://enterprise-knowledge-intelligence-dnyspiwpgmsxbfbrjjnmz7.streamlit.app/)

**[Launch the live application](https://enterprise-knowledge-intelligence-dnyspiwpgmsxbfbrjjnmz7.streamlit.app/)** | [Explore the source code](https://github.com/rahulsingh-csit/Enterprise-Knowledge-Intelligence)

> **Deployment:** Streamlit Community Cloud · **Version:** 2.0
>
> The app may go to sleep when inactive. If prompted, select **Yes, get this app back up!** and wait for it to start.

The included insurance claims and policy documents are fictional examples for demonstration purposes only. This project is not affiliated with Assurant or any other insurer.

## Key features

| Workspace | Capabilities |
| --- | --- |
| **Overview** | Colorful dashboard, session resource metrics, AI availability indicator, quick navigation, one-click insurance demo and workspace reset |
| **Document Assistant** | Multi-document upload (PDF, DOCX, TXT, Markdown), chunking, Gemini embeddings, in-memory FAISS, hybrid lexical/semantic retrieval, reciprocal rank fusion, citation-backed answers and conversational memory |
| **Data Analytics** | CSV/Excel ingestion, pandas cleaning, dataset preview, missing-value and duplicate reporting, statistical profiling, natural-language-to-SQL, manual SQL editor, read-only execution, Plotly charts and CSV export |
| **AI Workflow** | LangGraph orchestration with automatic or explicit routing to document retrieval, structured analytics, or both; evidence assembly, workflow traces, runtime and downloadable Markdown report |
| **Evaluation** | Reproducible retrieval Hit@3 and known-answer SQL checks, runtime measurement, optional Gemini-generated answer checks and CSV reports |

### Conversational document intelligence

- Answer questions using selected document excerpts, with `[Source n]` citations, filenames and page/section references.
- Rewrite follow-up questions using bounded conversation history, so questions such as “What is its threshold?” can be resolved in context.
- Inspect the interpreted search question and retrieved evidence; warn about citation indices that do not match retrieved sources.
- Use local keyword retrieval without an API key, or enable Gemini and index documents for semantic + lexical hybrid search.

### Structured data analytics

- Upload `.csv`, `.xlsx` or `.xls` files directly on the **Data Analytics** page.
- Clean whitespace and empty rows/columns; inspect column types, missing values, unique values, duplicates and descriptive statistics.
- Ask business questions in everyday language or write SQLite queries manually.
- Inspect generated SQL and query results, including aggregations, filters, groupings, rankings and trends.
- Create interactive bar, line and scatter charts with configurable axes.
- Download result tables as CSV. Results are bounded to 200 rows per query; narrow the query for larger exports.

### Agentic AI workflow

- **Documents:** retrieve and summarize evidence from uploaded documents.
- **Analytics:** use Gemini to plan a read-only SQL query and calculate answers from a dataset.
- **Both:** retrieve document evidence first, use relevant facts such as policy thresholds to plan SQL, and assemble a combined response based on actual query results.
- **Auto:** select a route based on the question and available resources (Gemini is required for automatic classification when both resources are loaded).
- Display the execution path and retrieved evidence alongside query results; export a Markdown report.

### User interface and appearance

- Responsive layout rules, gradient hero, color-coded KPI cards and quick-access workspace navigation.
- Native **Light**, **Dark** and **System** themes, including sidebar, widgets, tables and theme-aware charts.
- To change appearance, open the **⋮** menu at the upper-right and choose the theme (under Settings if shown).
- Adaptable card layouts and scrollable wide data tables for smaller screens.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Language | Python 3.11 (recommended) |
| LLM and embeddings | Google Gemini, LangChain Google GenAI |
| RAG and vector search | LangChain, FAISS, lexical retrieval, reciprocal rank fusion |
| Agent orchestration | LangGraph |
| Data analysis | Pandas, SQLite |
| File processing | PyPDF, python-docx, openpyxl, xlrd |
| User interface | Streamlit, custom CSS |
| Visualization | Plotly |
| Testing and deployment | unittest, GitHub Actions, Docker, Streamlit Community Cloud |

Default chat model: `gemini-3.5-flash-lite`  
Default embedding model: `models/gemini-embedding-001`

Model names are configurable because availability can differ by account and provider. Use a model available to your Google API key if a model error occurs.

## System architecture

```mermaid
flowchart TD
    U["User / Streamlit workspace"] --> R["LangGraph router"]
    U --> D["Document assistant"]
    U --> A["Data analytics"]
    R -->|Documents or both| D
    R -->|Analytics| A
    D --> I["Text extraction + chunking"]
    I --> S["Lexical retrieval + FAISS / Gemini embeddings"]
    S --> G["Gemini cited response or offline evidence"]
    G -->|Both route: document evidence| A
    A --> P["Pandas cleaning + dataset schema"]
    P --> Q["Gemini SQL planner or manual SQL"]
    Q --> DB["Read-only in-memory SQLite"]
    DB --> V["Result table + Plotly charts"]
    G --> C["Evidence and results"]
    V --> C
    C --> O["Workspace results / exports"]
```

The LangGraph workflow is bounded: router → document retrieval and/or SQL analytics → evidence assembly. The combined route executes document retrieval before analytics. Manual SQL and keyword retrieval also work independently without the graph or a Gemini key.

## Try the live insurance demo

1. Open the [deployed application](https://enterprise-knowledge-intelligence-dnyspiwpgmsxbfbrjjnmz7.streamlit.app/).
2. Select **Load insurance demo** in the sidebar. It loads 10 fictional claims and four indexed document chunks with local retrieval, without API calls.
3. To test without consuming Gemini quota, switch **Enable Gemini AI** off.
4. Go to **Data Analytics → SQL editor** and run the included example queries.
5. Open **Document Assistant** and ask about the manual review threshold. In offline mode, the app displays retrieved passages rather than an AI-generated answer.
6. Open **AI Workflow**, select the documents route, and ask the same question to see the trace and sources.
7. Open **Evaluation** and click **Run benchmark** to reproduce the offline checks.

### AI-powered examples

With a valid Gemini configuration, enable AI. For hybrid document search, upload the sample documents from [data/sample_docs](data/sample_docs/) and click **Index documents** with Gemini enabled.

| Module | Example question |
| --- | --- |
| Document Assistant | What is the claims review policy? |
| Follow-up memory | What is its threshold? |
| Data Analytics | What is the average claim amount? |
| Data Analytics | Rank regions by total claim amount. |
| Combined workflow | What is the policy threshold for manual review, and which claims exceed it? |

For the last question, load both documents and the dataset. The expected threshold is **INR 50,000** and the claims strictly above it are **104, 105, 107 and 109**, if the generated SQL is correct. Inspect citations and SQL results before relying on the response.

### Example SQL

```sql
SELECT Region, SUM(ClaimAmount) AS total_claim_amount
FROM dataset
GROUP BY Region
ORDER BY total_claim_amount DESC;
```

Expected results for the included synthetic dataset:

| Region | Total claim amount (INR) |
| --- | ---: |
| North | 170,000 |
| South | 125,000 |
| East | 110,000 |
| West | 100,000 |
| **Overall** | **505,000** |

Average claim amount: **INR 50,500**.

## Evaluation and deployment verification

The live application was checked on **22 December 2026** using its built-in insurance demo.

| Offline benchmark metric | Result | Scope |
| --- | --- | --- |
| Retrieval Hit@3 | **100% (4/4)** | Reference phrase found among the top 3 retrieved passages |
| SQL correctness | **100% (6/6)** | Known-answer checks for the included SQL examples |
| Total | **10/10 checks passed** | Small deterministic synthetic test suite |
| Observed benchmark runtime | 0.03 s | One observed run; not a performance guarantee |

**Live checks completed:** dashboard and navigation, native dark theme, sample dataset profiling (10 rows, 7 columns, 0 missing cells, 0 duplicate rows), manual SQL, interactive regional chart, offline benchmark and document-only LangGraph workflow. Gemini configuration was visible as enabled. Live Gemini generation, custom file uploads and mobile rendering were not independently tested during this deployment review.

The evaluation suite measures a narrow set of reproducible checks, not general-purpose model accuracy. The optional generated-answer benchmark checks reference phrase coverage and citation indices; it does not measure formal faithfulness, fairness or RAGAS scores.

## Run locally

### 1. Clone the repository

```powershell
git clone https://github.com/rahulsingh-csit/Enterprise-Knowledge-Intelligence.git
cd Enterprise-Knowledge-Intelligence
```

### 2. Create an environment and install dependencies

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` instead of changing execution policies. Streamlit 1.51+ is required for the custom native light and dark theme configuration.

### 3. Configure Gemini (optional)

Get your own API key from [Google AI Studio](https://aistudio.google.com/).

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

On macOS/Linux: `cp .env.example .env`.

Edit `.env` with your own key:

```env
GOOGLE_API_KEY=your_api_key_here
CHAT_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=models/gemini-embedding-001
```

Keep `.env` private. Do not commit API keys. A key is not necessary for offline document retrieval, manual SQL or the offline benchmark.

### 4. Start the app

```bash
python -m streamlit run app.py
```

Visit [http://localhost:8501](http://localhost:8501).

## Repository structure

```text
Enterprise-Knowledge-Intelligence/
├── app.py                      # Streamlit entry point and five workspaces
├── src/
│   ├── config.py               # Environment settings and input limits
│   ├── ai.py                   # Gemini calls and response parsing
│   ├── document_loader.py      # Document extraction
│   ├── vector_store.py         # Chunking and hybrid retrieval
│   ├── rag.py                  # Conversational RAG and citations
│   ├── analytics_agent.py      # Data profiling and bounded SQL
│   ├── workflow.py             # LangGraph agent orchestration
│   ├── demo.py                 # Demo fixtures and sample SQL
│   ├── evaluation.py           # Reproducible benchmarks
│   └── ui.py                   # Reusable UI markup
├── assets/
│   └── styles.css              # Responsive, theme-aware styling
├── data/
│   ├── sample_claims.csv       # Synthetic claims dataset
│   └── sample_docs/           # Fictional insurance documents
├── tests/
│   ├── test_project.py        # Unit and integration tests
│   └── test_ui.py             # Theme and UI smoke tests
├── .streamlit/config.toml      # Native themes and server settings
├── .github/workflows/ci.yml     # Automated GitHub tests
├── evaluate.py                # CLI evaluation
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variable template
├── Dockerfile                 # Container configuration
└── README.md
```

## Testing

```bash
python -m unittest discover -s tests -v
python evaluate.py
```

Optional evaluation with Gemini (uses API quota):

```bash
python evaluate.py --ai
```

GitHub Actions is configured to install dependencies, run unit/integration tests and the offline benchmark, and check Python compilation on pushes and pull requests. The offline benchmark is deterministic and does not require an API key.

## Deployment

**Current live deployment:** [Streamlit Community Cloud](https://enterprise-knowledge-intelligence-dnyspiwpgmsxbfbrjjnmz7.streamlit.app/)

To deploy your own instance:

1. Fork this repository or push the project files to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
3. Select the repository, branch `main` and entry point `app.py`. Use Python 3.11 if available.
4. Configure your private Streamlit Secrets in the app settings:

```toml
GOOGLE_API_KEY = "your_api_key_here"
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "models/gemini-embedding-001"
```

5. Deploy, then repeat the demo walkthrough. Without secrets, the offline features remain available.

Do not commit `.env`, private Streamlit secrets, virtual environments, uploaded documents or serialized vector stores.

### Docker (alternative)

```bash
docker build -t knowledge-intelligence .
docker run --rm -p 8501:8501 --env-file .env knowledge-intelligence
```

Omit `--env-file .env` for offline operation if you have no local environment file.

## Security, privacy and limitations

- **Scoped SQL execution:** in-memory SQLite, query-only authorization, function allowlist, execution deadline and bounded result size. No arbitrary Python execution or pickle deserialization. Valid SQL can still be analytically incorrect.
- **Upload limits:** up to 10 document files, 10 MB each, and 3,000 indexed chunks. Datasets are limited to 10 MB, 100,000 rows and 100 columns; Excel reads the first sheet. PDF extraction requires readable text, and scanned PDFs may require OCR.
- **Data privacy:** AI mode sends relevant questions, document excerpts and document text for embeddings to Google. SQL planning sends schema and questions; the combined summary may send up to 20 rows of computed output. Only use synthetic or authorized data. Never upload confidential information to a public demo.
- **Session resources:** document indexes, uploaded data and chat history are session-scoped and not durably stored. Refreshing or restarting may require re-uploading.
- **Public API usage:** a deployed Gemini key can be consumed by visitors. Authentication, per-user rate limiting and provider budget controls are recommended before sharing the app widely.
- **Secret management:** never commit real keys. If a key was ever exposed, revoke or rotate it and remove it from repository history.
- **Portfolio scope:** this is a prototype, not a production claims, fraud detection or compliance decision system. Validate all AI-generated policy interpretations and numerical results.

## Future improvements

- Authentication and per-user API quotas.
- Persistent, access-controlled knowledge bases.
- OCR for scanned documents and more advanced analytics.
- Larger retrieval benchmarks and human evaluation of generated answers.
- Additional mobile usability and accessibility testing.

## Author

**Rahul Singh** — MCA, National Institute of Technology Raipur

[GitHub](https://github.com/rahulsingh-csit) · [LinkedIn](https://linkedin.com/in/rahul-singh-65a146196)

If you find this project useful, consider starring the repository.
