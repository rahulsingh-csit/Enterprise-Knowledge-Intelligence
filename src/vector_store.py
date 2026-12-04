from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, validate_config

def get_embeddings():
    validate_config()
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

def build_vector_store(documents):
    if not documents:
        raise ValueError("No readable document text was found.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("Documents were empty after text extraction.")
    return FAISS.from_documents(chunks, get_embeddings()), len(chunks)

def save_vector_store(store, folder="faiss_index"):
    Path(folder).mkdir(parents=True, exist_ok=True)
    store.save_local(folder)

def load_vector_store(folder="faiss_index"):
    folder = Path(folder)
    if not folder.exists():
        return None
    # Only load indexes created by this application's own indexing workflow.
    return FAISS.load_local(
        str(folder), get_embeddings(), allow_dangerous_deserialization=True
    )
