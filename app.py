"""Streamlit entry point. User data stays isolated to the browser session."""
import hashlib
import os
from time import perf_counter
import pandas as pd
import plotly.express as px
import streamlit as st

# Streamlit Cloud secrets are read before model configuration is imported.
try:
    for secret_name in ("GOOGLE_API_KEY", "CHAT_MODEL", "EMBEDDING_MODEL"):
        if secret_name in st.secrets:
            os.environ.setdefault(secret_name, str(st.secrets[secret_name]))
except FileNotFoundError:
    pass

from src.config import api_available, CHAT_MODEL
from src.document_loader import load_uploaded_files
from src.vector_store import build_vector_store
from src.rag import answer_question
from src.analytics_agent import (load_dataset, clean_dataset, get_dataset_profile,
                                 run_sql, analyze_question, export_csv)
from src.demo import sample_data, sample_documents, EXAMPLES
from src.evaluation import evaluate_demo, evaluate_generated_answers
from src.workflow import build_workflow
from src.ui import (stylesheet_html, brand_html, label_html, hero_html, header_html,
                    kpis_html, feature_html, status_html, workflow_html)

st.set_page_config(page_title="Enterprise Knowledge Intelligence", page_icon="✦", layout="wide", initial_sidebar_state="auto")
st.html(stylesheet_html())
for key, value in {"knowledge": None, "doc_count": 0, "doc_mode": None, "messages": [],
                   "dataframe": None, "dataset_name": None, "dataset_hash": None,
                   "analysis": None, "agent_result": None, "agent_history": [],
                   "evaluation": None, "answer_evaluation": None, "demo_dataset": False, "dataset_reset": 0,
                   "doc_reset": 0, "workspace_page": "Overview", "workspace_notice": None}.items():
    if key not in st.session_state:
        st.session_state[key] = value
s = st.session_state

def error_message(exc):
    # Never render model provider errors that may contain credentials/request data.
    if isinstance(exc, ValueError):
        message = str(exc)
        if "API" not in message and "key" not in message.lower():
            return message[:400]
    return "The operation failed. Check the input, Gemini configuration, connection and quota, then retry."

def reset_document():
    s.messages = []
    s.agent_result = None
    s.agent_history = []

def set_dataset(df, name, fingerprint=None, demo=False):
    s.dataframe = df
    s.dataset_name = name
    s.dataset_hash = fingerprint
    s.demo_dataset = demo
    s.analysis = None
    s.agent_result = None
    s.agent_history = []

def index_documents(docs, use_ai):
    kb, count = build_vector_store(docs, use_ai=use_ai)
    s.knowledge, s.doc_count, s.doc_mode = kb, count, use_ai
    reset_document()

def show_sources(result):
    if result.get("invalid_citations"):
        st.warning("The generated answer cites a source outside the retrieved set. Verify before using.")
    if result.get("standalone_question"):
        with st.expander("Interpreted search question"):
            st.write(result["standalone_question"])
    if result.get("sources"):
        with st.expander("Retrieved evidence"):
            for src in result["sources"]:
                st.write(f'Source {src["id"]} · {src["source"]} · page/section {src["page"]}')
                st.text(src["excerpt"])

def show_analysis(result, prefix):
    if result.get("explanation"):
        st.caption(result["explanation"])
    st.code(result["sql"], language="sql")
    table = result["result"]
    if result.get("truncated"):
        st.warning("Result exceeds 200 rows. Showing the first 200; narrow the SQL query for a full export.")
    st.dataframe(table, use_container_width=True, hide_index=True, height=min(420, max(110, 36*(len(table)+1))))
    if table.empty:
        st.info("No matching rows.")
    elif len(table) == 1 and len(table.columns) == 1:
        st.metric(str(table.columns[0]), str(table.iloc[0,0]))
    else:
        numeric = list(table.select_dtypes(include="number").columns)
        if numeric and len(table.columns) > 1:
            with st.expander("Visualization", expanded=True):
                x = st.selectbox("X / category", list(table.columns), key=prefix+"_x")
                y_options = [c for c in numeric if c != x]
                if y_options:
                    y = st.selectbox("Y / value", y_options, key=prefix+"_y")
                    types = ["bar","line","scatter","none"]
                    suggested = result.get("chart")
                    chart = st.selectbox("Chart", types, index=types.index(suggested) if suggested in types else 0,
                                         key=prefix+"_chart")
                    if chart != "none":
                        kwargs = {"x": x, "y": y}
                        # A small categorical chart uses the active native theme palette.
                        if (chart == "bar" and 1 < len(table) <= 12 and not table[x].isna().any()
                                and not pd.api.types.is_numeric_dtype(table[x])):
                            kwargs["color"] = x
                        if chart == "line":
                            kwargs["markers"] = True
                        fig = {"bar":px.bar,"line":px.line,"scatter":px.scatter}[chart](table, **kwargs)
                        fig.update_layout(height=350, margin=dict(l=12, r=12, t=20, b=12),
                                          showlegend=False, hovermode="closest",
                                          xaxis_title=str(x).replace("_", " ").title(),
                                          yaxis_title=str(y).replace("_", " ").title())
                        st.plotly_chart(fig, theme="streamlit", use_container_width=True, key=prefix+"_plot",
                                        config={"displaylogo":False,"responsive":True})
                else:
                    st.caption("Select a different X column or use the table.")
    st.download_button("Download result CSV", export_csv(table), "analysis.csv", "text/csv", key=prefix+"_download")

PAGES = ["Overview", "Document Assistant", "Data Analytics", "AI Workflow", "Evaluation"]
NAV_ICONS = {"Overview":"◈", "Document Assistant":"▤", "Data Analytics":"▥",
             "AI Workflow":"✦", "Evaluation":"✓"}

def navigate(page):
    # Widget callbacks run before the next script run, so the radio selection
    # can safely change while all module/session data remains intact.
    s.workspace_page = page

def load_demo():
    try:
        # Local demo indexing needs no API quota.
        index_documents(sample_documents(), False)
        set_dataset(sample_data(), "sample_claims.csv", demo=True)
        s.doc_reset += 1
        s.dataset_reset += 1
        s.workspace_notice = ("success", "Synthetic insurance demo loaded.")
    except Exception as exc:
        s.workspace_notice = ("error", error_message(exc))

def reset_workspace():
    s.knowledge = None
    s.doc_count = 0
    s.doc_mode = None
    reset_document()
    set_dataset(None, None)
    s.dataset_reset += 1
    s.doc_reset += 1
    s.workspace_notice = ("success", "Workspace reset.")

with st.sidebar:
    st.html(brand_html())
    st.html(label_html("Workspace"))
    page = st.radio("Workspace", PAGES, format_func=lambda p: f"{NAV_ICONS[p]}   {p}",
                    label_visibility="collapsed", key="workspace_page")
    st.divider()
    st.html(label_html("AI connection"))
    use_ai = st.toggle("Enable Gemini AI", value=api_available(), disabled=not api_available())
    st.html(status_html(use_ai))
    if use_ai:
        st.caption(f"Model: {CHAT_MODEL}")
        with st.expander("AI privacy notice"):
            st.warning("AI mode sends document text, questions, schema and (for combined insights) result excerpts to Google's API. Use only synthetic or authorized data.")
    else:
        st.caption("Local retrieval and manual SQL remain available. Set GOOGLE_API_KEY for generated answers.")
    st.divider()
    st.html(label_html("Session resources"))
    st.caption(f"Documents: {s.doc_count} chunks")
    st.caption(f"Dataset: {s.dataset_name or 'None'}")
    st.button("Load insurance demo", type="primary", use_container_width=True, on_click=load_demo, key="sidebar_demo")
    st.button("Reset workspace", use_container_width=True, on_click=reset_workspace)
    st.divider()
    st.html(label_html("Appearance"))
    st.caption("☀ Light  ·  ☾ Dark  ·  System")
    st.caption("Switch theme from the ⋮ menu at the top right → Settings.")
    st.html('<div class="ki-footnote">Workspace data stays in this session.</div>')

if s.workspace_notice:
    kind, message = s.workspace_notice
    (st.success if kind == "success" else st.error)(message)
    s.workspace_notice = None

if page == "Overview":
    st.html(hero_html(use_ai))
    st.html(kpis_html([
        ("Indexed chunks", f"{s.doc_count:,}", "Document knowledge base", "▤", "purple"),
        ("Dataset rows", f"{0 if s.dataframe is None else len(s.dataframe):,}",
         s.dataset_name or "No dataset selected", "▥", "blue"),
        ("AI connection", "Enabled" if use_ai else "Offline",
         "Gemini ready" if use_ai else "Local processing", "✦", "teal")
    ]))
    st.subheader("Explore your workspace")
    features = [
        ("Document Assistant","Chat with PDFs and other documents, with source citations and conversational memory.","▤","purple"),
        ("Data Analytics","Upload a CSV or Excel file, profile it, ask questions and visualize results.","▥","blue"),
        ("AI Workflow","Route a question to document retrieval, structured analysis or both.","✦","teal"),
        ("Evaluation","Check known-answer SQL accuracy, retrieval performance and optional model responses.","✓","amber")
    ]
    for start in (0, 2):
        for col, (title, description, icon, accent) in zip(st.columns(2, gap="medium"), features[start:start+2]):
            with col:
                with st.container(border=True):
                    st.html(feature_html(title, description, icon, accent))
                    st.button(f"Open {title} →", key=f"open_{title}", use_container_width=True,
                              on_click=navigate, args=(title,))
    with st.container(border=True):
        st.subheader("Start with the insurance demo")
        st.write("Explore a fictional claims dataset and sample policy documents. No confidential information or API key is required for local mode.")
        st.button("Load sample workspace", type="primary", on_click=load_demo, key="overview_demo")

elif page == "Document Assistant":
    st.html(header_html("Document Assistant", "Conversational retrieval with citations and session memory.", "▤", "purple"))
    uploads = st.file_uploader("Upload PDF, DOCX, TXT or Markdown documents",
                               type=["pdf","docx","txt","md"], accept_multiple_files=True,
                               key=f"documents_{s.doc_reset}", help="Up to 10 files, 10 MB each.")
    c1,c2 = st.columns([2,1])
    if c1.button("Index documents", type="primary", disabled=not uploads):
        try:
            with st.spinner("Reading and indexing documents…"):
                index_documents(load_uploaded_files(uploads), use_ai)
            st.success(f"Indexed {s.doc_count} chunks.")
        except Exception as e:
            st.error(error_message(e))
    if c2.button("Clear conversation"):
        reset_document()
        st.rerun()
    if s.knowledge is None:
        st.info("Upload and index documents, or load the insurance demo.")
    else:
        st.caption(f"{s.doc_count} indexed chunks · {'Hybrid FAISS + keyword' if s.doc_mode else 'Local keyword'} retrieval")
        if use_ai and not s.doc_mode:
            st.info("This index uses local retrieval. Re-index uploaded documents with AI enabled to use Gemini embeddings and FAISS.")
    for msg in s.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("result"):
                show_sources(msg["result"])
    question = st.chat_input("Ask about your documents", disabled=s.knowledge is None, max_chars=2000)
    if question:
        history = list(s.messages)
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching and answering…"):
                    result = answer_question(s.knowledge, question, history, use_ai=use_ai)
                st.markdown(result["answer"])
                show_sources(result)
                s.messages = (s.messages + [{"role":"user","content":question},
                              {"role":"assistant","content":result["answer"],"result":result}])[-40:]
            except Exception as e:
                st.error(error_message(e))

elif page == "Data Analytics":
    st.html(header_html("Data Analytics", "Upload a spreadsheet, profile its data and ask business questions.", "▥", "blue"))
    upload = st.file_uploader("Upload CSV / Excel dataset", type=["csv","xlsx","xls"],
                              key=f"dataset_{s.dataset_reset}", help="Up to 10 MB, 100,000 rows, 100 columns; first Excel sheet.")
    if upload is not None:
        fingerprint = hashlib.sha256(upload.getvalue()).hexdigest()
        if fingerprint != s.dataset_hash:
            try:
                df = clean_dataset(load_dataset(upload))
                set_dataset(df, upload.name, fingerprint)
            except Exception as e:
                set_dataset(None, None)
                st.error(error_message(e))
    df = s.dataframe
    if df is None:
        st.info("Select a CSV or Excel file here, or load the insurance demo.")
    else:
        st.success(f"Loaded {s.dataset_name}")
        st.html(kpis_html([
            ("Dataset rows", f"{len(df):,}", "Records available", "▥", "purple"),
            ("Columns", len(df.columns), "Fields detected", "▤", "blue"),
            ("Missing cells", f"{int(df.isna().sum().sum()):,}", "Data quality", "◌", "teal"),
            ("Duplicate rows", f"{int(df.duplicated().sum()):,}", "Repeated records", "≋", "amber")
        ]))
        with st.expander("Dataset preview and profile", expanded=True):
            st.dataframe(df.head(25), use_container_width=True, hide_index=True)
            st.dataframe(get_dataset_profile(df), use_container_width=True, hide_index=True)
            st.dataframe(df.describe(include="all").T, use_container_width=True)
        mode = st.radio("Analysis method", ["Natural-language AI", "SQL editor"], horizontal=True,
                        index=0 if use_ai else 1)
        if mode == "Natural-language AI":
            with st.form("ai_question"):
                q = st.text_input("Ask your data", placeholder="Which region has the highest total claim amount?", max_chars=2000)
                submit = st.form_submit_button("Analyze", type="primary", disabled=not use_ai)
            if not use_ai:
                st.info("Enable Gemini to use natural-language analytics. Manual SQL remains available.")
            if submit:
                s.analysis = None
                try:
                    start = perf_counter()
                    with st.spinner("Planning and executing SQL…"):
                        result = analyze_question(df, q, True)
                    result["elapsed"] = perf_counter()-start
                    s.analysis = result
                except Exception as e:
                    st.error(error_message(e))
        else:
            examples = EXAMPLES if s.demo_dataset else {"Preview rows": "SELECT * FROM dataset LIMIT 10",
                                                         "Total rows": "SELECT COUNT(*) AS row_count FROM dataset"}
            selected = st.selectbox("SQL example", list(examples))
            with st.form("sql_form_"+selected):
                sql = st.text_area("Read-only SQLite SQL", value=examples[selected], height=150, max_chars=12000)
                submit = st.form_submit_button("Run query", type="primary")
            if submit:
                s.analysis = None
                try:
                    start = perf_counter()
                    table, truncated = run_sql(df, sql)
                    s.analysis = {"sql":sql,"result":table,"truncated":truncated,"chart":"bar","elapsed":perf_counter()-start}
                except Exception as e:
                    st.error(error_message(e))
        if s.analysis:
            st.subheader("Analysis results")
            st.caption(f'Completed in {s.analysis["elapsed"]:.2f}s')
            show_analysis(s.analysis, "analytics_" + hashlib.sha1(s.analysis["sql"].encode()).hexdigest()[:12])

elif page == "AI Workflow":
    st.html(header_html("LangGraph AI Workflow", "Ask questions across documents and structured business data.", "✦", "teal"))
    st.html(workflow_html())
    st.caption("Load both a knowledge base and a dataset to use the combined route.")
    mode = st.radio("Route", ["auto","documents","analytics","both"], horizontal=True)
    with st.form("workflow_question"):
        question = st.text_input("Business question", placeholder="What is the review threshold, and which claims exceed it?", max_chars=2000)
        submit = st.form_submit_button("Run workflow", type="primary")
    if submit:
        s.agent_result = None
        try:
            if not question.strip():
                raise ValueError("Enter a question.")
            start = perf_counter()
            with st.spinner("Executing bounded agent workflow…"):
                result = build_workflow().invoke({"question":question,"mode":mode,"use_ai":use_ai,
                                                  "knowledge":s.knowledge,"dataframe":s.dataframe,
                                                  "history":s.agent_history,"trace":[]})
            result["elapsed"] = perf_counter()-start
            s.agent_result = result
            s.agent_history = (s.agent_history + [{"role":"user","content":question},
                              {"role":"assistant","content":result["answer"]}])[-8:]
        except Exception as e:
            st.error(error_message(e))
    if s.agent_result:
        result = s.agent_result
        st.caption(" → ".join(result["trace"]) + f' · {result["elapsed"]:.2f}s')
        st.markdown(result["answer"])
        if result.get("document"):
            show_sources(result["document"])
        if result.get("analytics"):
            show_analysis(result["analytics"], "workflow_" + hashlib.sha1(result["analytics"]["sql"].encode()).hexdigest()[:12])
        report = result["answer"]
        if result.get("analytics"):
            data = result["analytics"]
            report += "\n\nSQL query:\n" + data["sql"] + "\n\nResults (CSV):\n" + data["result"].to_csv(index=False)
            if data["truncated"]:
                report += "\nResult is truncated to 200 rows."
        if result.get("document"):
            report += "\n\nRetrieved evidence:\n" + "\n".join(
                f'[Source {item["id"]}] {item["source"]} — page/section {item["page"]}: {item["excerpt"]}'
                for item in result["document"]["sources"]
            )
        st.download_button("Download workflow report", report, "workflow_report.md", "text/markdown")
    if st.button("Clear workflow conversation"):
        s.agent_result = None
        s.agent_history = []
        st.rerun()

elif page == "Evaluation":
    st.html(header_html("Evaluation", "Measure retrieval and known-answer SQL correctness on synthetic examples.", "✓", "amber"))
    st.caption("These checks are not a formal LLM faithfulness or bias benchmark.")
    eval_ai = st.checkbox("Use Gemini embeddings for retrieval evaluation (API calls)", value=False, disabled=not use_ai)
    if st.button("Run benchmark", type="primary"):
        try:
            with st.spinner("Running benchmark…"):
                s.evaluation = evaluate_demo(eval_ai)
        except Exception as e:
            st.error(error_message(e))
    if s.evaluation:
        report, seconds = s.evaluation
        st.html(kpis_html([
            ("Retrieval hit@3", f'{report[report.type=="Retrieval hit@3"].passed.mean():.0%}', "Reference phrase checks", "▤", "purple"),
            ("SQL correctness", f'{report[report.type=="SQL correctness"].passed.mean():.0%}', "Known-answer queries", "✓", "teal"),
            ("Total runtime", f"{seconds:.2f}s", "Benchmark duration", "◷", "blue")
        ]))
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.download_button("Download benchmark CSV", export_csv(report), "evaluation.csv", "text/csv")

    st.divider()
    st.subheader("Optional generated-answer checks")
    st.caption("Checks reference keyword coverage and valid citation indices. It does not prove factual accuracy, faithfulness, or fairness.")
    if st.button("Evaluate Gemini answers (uses API quota)", disabled=not use_ai):
        try:
            with st.spinner("Generating and checking sample answers…"):
                s.answer_evaluation = evaluate_generated_answers()
        except Exception as e:
            st.error(error_message(e))
    if s.answer_evaluation is not None:
        st.dataframe(s.answer_evaluation, use_container_width=True, hide_index=True)
        st.download_button("Download answer evaluation CSV", export_csv(s.answer_evaluation), "answer_evaluation.csv", "text/csv")
