
import streamlit as st
import pandas as pd
import plotly.express as px

from src.config import validate_config

from src.document_loader import (
    load_uploaded_files,
    SUPPORTED_EXTENSIONS
)

from src.vector_store import (
    build_vector_store,
    save_vector_store,
    load_vector_store
)

from src.rag import answer_question

from src.analytics_agent import (
    load_dataset,
    clean_dataset,
    get_dataset_profile,
    analyze_question
)


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Enterprise Knowledge Intelligence",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Enterprise Knowledge Intelligence")

st.caption(
    "AI-powered document intelligence and business data analytics."
)


# =====================================
# 2. SESSION STATE
# =====================================

defaults = {
    "messages": [],
    "vector_store": None,
    "chunk_count": 0,
    "dataframe": None,
    "dataset_name": None,
    "analytics_history": []
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================
# 3. LOAD SAVED VECTOR DATABASE
# =====================================

if st.session_state.vector_store is None:

    try:
        st.session_state.vector_store = load_vector_store()

    except Exception:
        pass


# =====================================
# 4. MAIN TABS
# =====================================

document_tab, analytics_tab = st.tabs([
    "📚 Document Assistant",
    "📊 Data Analytics"
])


# =====================================
# 5. DOCUMENT ASSISTANT
# =====================================

with document_tab:

    with st.sidebar:

        st.header("Document Knowledge Base")

        uploads = st.file_uploader(
            "Upload PDF, DOCX, TXT or MD",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key="document_upload"
        )

        if st.button(
            "Process Documents",
            key="process_documents",
            type="primary",
            use_container_width=True
        ):

            try:
                validate_config()

                if not uploads:
                    st.warning("Upload documents first.")

                else:

                    with st.spinner("Processing documents..."):

                        docs = load_uploaded_files(uploads)

                        store, count = build_vector_store(docs)

                        save_vector_store(store)

                        st.session_state.vector_store = store

                        st.session_state.chunk_count = count

                        st.session_state.messages = []

                    st.success(
                        f"Successfully indexed {count} chunks."
                    )

            except Exception as exc:
                st.error(f"Document processing error: {exc}")


        if st.button(
            "Load Saved Knowledge",
            key="load_knowledge",
            use_container_width=True
        ):

            try:
                validate_config()

                store = load_vector_store()

                if store is None:
                    st.warning("No saved index found.")

                else:
                    st.session_state.vector_store = store
                    st.session_state.messages = []

                    st.success("Knowledge base loaded.")

            except Exception as exc:
                st.error(str(exc))


        st.divider()

        if st.button(
            "Clear Conversation",
            key="clear_document_chat",
            use_container_width=True
        ):

            st.session_state.messages = []
            st.rerun()


        st.caption(
            "Supported: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )


    st.subheader("Conversational Document Assistant")

    if st.session_state.vector_store is not None:

        st.success(
            f"Knowledge base ready | "
            f"Chunks: {st.session_state.chunk_count or 'Saved index'}"
        )

    else:

        st.info(
            "Upload and process documents from the sidebar."
        )


    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("Retrieved Sources"):

                    for source in message["sources"]:

                        st.markdown(
                            f"**{source['source']}** "
                            f"· Page {source['page']}"
                        )

                        st.caption(source["excerpt"])


    question = st.chat_input(
        "Ask something about your documents...",
        key="document_question"
    )


    if question:

        chat_history = list(
            st.session_state.messages
        )

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)


        with st.chat_message("assistant"):

            if st.session_state.vector_store is None:

                answer = "Please process documents first."
                sources = []

                st.warning(answer)

            else:

                try:

                    with st.spinner("Searching documents..."):

                        response = answer_question(
                            vector_store=st.session_state.vector_store,
                            question=question,
                            chat_history=chat_history
                        )

                    answer = response["answer"]
                    sources = response["sources"]

                    st.markdown(answer)

                    if sources:

                        with st.expander("Retrieved Sources"):

                            for source in sources:

                                st.markdown(
                                    f"**{source['source']}** "
                                    f"· Page {source['page']}"
                                )

                                st.caption(source["excerpt"])


                except Exception as exc:

                    answer = f"Error: {exc}"
                    sources = []

                    st.error(answer)


        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })


# =====================================
# 6. DATA ANALYTICS MODULE
# =====================================

with analytics_tab:

    st.header("📊 AI-Powered Data Analytics")

    st.write(
        "Upload your CSV or Excel dataset and ask questions "
        "in natural language."
    )


    # ---------------------------------
    # DATASET UPLOAD
    # ---------------------------------

    uploaded_dataset = st.file_uploader(
        "Upload CSV or Excel Dataset",
        type=["csv", "xlsx", "xls"],
        key="analytics_upload"
    )


    if uploaded_dataset is not None:

        try:

            # Avoid processing the same file repeatedly
            if (
                st.session_state.dataset_name
                != uploaded_dataset.name
            ):

                with st.spinner("Loading dataset..."):

                    df = load_dataset(uploaded_dataset)

                    df = clean_dataset(df)

                    st.session_state.dataframe = df

                    st.session_state.dataset_name = uploaded_dataset.name

                    st.session_state.analytics_history = []


        except Exception as exc:

            st.error(f"Dataset loading error: {exc}")


    df = st.session_state.dataframe


    # ---------------------------------
    # DATASET DASHBOARD
    # ---------------------------------

    if df is not None:

        st.success(
            f"Dataset loaded: {st.session_state.dataset_name}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Rows",
            f"{df.shape[0]:,}"
        )

        col2.metric(
            "Total Columns",
            df.shape[1]
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )


        # ---------------------------------
        # DATASET PREVIEW
        # ---------------------------------

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )


        # ---------------------------------
        # DATASET PROFILE
        # ---------------------------------

        with st.expander("View Dataset Profile"):

            profile = get_dataset_profile(df)

            st.json(profile)

            st.subheader("Statistical Summary")

            st.dataframe(
                df.describe(include="all").transpose(),
                use_container_width=True
            )


        # ---------------------------------
        # AI ANALYTICS QUESTION
        # ---------------------------------

        st.divider()

        st.subheader("Ask Your Data")

        st.caption(
            "Example: Which region has the highest total sales?"
        )


        analytics_question = st.text_input(
            "Enter your business question",
            key="analytics_question"
        )


        if st.button(
            "Analyze Dataset",
            type="primary",
            key="analyze_dataset"
        ):

            if not analytics_question.strip():

                st.warning("Please enter a question.")

            else:

                try:

                    validate_config()

                    with st.spinner(
                        "Gemini is planning your analysis..."
                    ):

                        result = analyze_question(
                            df,
                            analytics_question
                        )


                    st.session_state.analytics_history.append({
                        "question": analytics_question,
                        "result": result
                    })


                except Exception as exc:

                    st.error(
                        f"Analytics error: {exc}"
                    )


        # ---------------------------------
        # DISPLAY ANALYTICS RESULTS
        # ---------------------------------

        if st.session_state.analytics_history:

            latest = st.session_state.analytics_history[-1]

            st.divider()

            st.subheader("Analysis Results")

            st.write(
                latest["result"]["explanation"]
            )

            result_df = latest["result"]["result"]

            if result_df is not None:

                st.dataframe(
                    result_df,
                    use_container_width=True
                )


                # ---------------------------------
                # VISUALIZATION
                # ---------------------------------

                chart_type = latest["result"]["chart_type"]

                if (
                    chart_type != "none"
                    and len(result_df.columns) >= 2
                    and not result_df.empty
                ):

                    st.subheader("Data Visualization")

                    x_col = result_df.columns[0]
                    y_col = result_df.columns[1]

                    if chart_type == "bar":

                        fig = px.bar(
                            result_df,
                            x=x_col,
                            y=y_col,
                            title=latest["question"]
                        )

                    elif chart_type == "line":

                        fig = px.line(
                            result_df,
                            x=x_col,
                            y=y_col,
                            markers=True,
                            title=latest["question"]
                        )

                    elif chart_type == "pie":

                        fig = px.pie(
                            result_df,
                            names=x_col,
                            values=y_col,
                            title=latest["question"]
                        )

                    elif chart_type == "scatter":

                        fig = px.scatter(
                            result_df,
                            x=x_col,
                            y=y_col,
                            title=latest["question"]
                        )

                    else:

                        fig = None


                    if fig is not None:

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )


                # ---------------------------------
                # DOWNLOAD RESULTS
                # ---------------------------------

                csv_data = result_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Analysis Results",
                    data=csv_data,
                    file_name="analytics_results.csv",
                    mime="text/csv"
                )


        # ---------------------------------
        # PREVIOUS ANALYTICS QUESTIONS
        # ---------------------------------

        with st.expander("Previous Analytics Questions"):

            for item in reversed(
                st.session_state.analytics_history
            ):

                st.markdown(
                    f"**Question:** {item['question']}"
                )

                st.caption(
                    f"Operation: {item['result']['operation']}"
                )


    else:

        st.info(
            "Upload a CSV or Excel dataset to begin analytics."
        )


# =====================================
# 7. FOOTER
# =====================================

st.divider()

st.caption(
    "Enterprise Knowledge Intelligence | "
    "Gemini + LangChain + FAISS + Pandas + Plotly"
)
