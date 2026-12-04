from pathlib import Path
import tempfile
from typing import Iterable
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

def load_one_file(path: str | Path) -> list[Document]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif suffix == ".docx":
        docs = Docx2txtLoader(str(path)).load()
    elif suffix in {".txt", ".md"}:
        docs = TextLoader(str(path), encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    cleaned = []
    for page_num, doc in enumerate(docs, start=1):
        content = " ".join(doc.page_content.split())
        if content:
            metadata = dict(doc.metadata)
            metadata["source"] = path.name
            metadata.setdefault("page", page_num)
            cleaned.append(Document(page_content=content, metadata=metadata))
    return cleaned

def load_uploaded_files(uploaded_files: Iterable) -> list[Document]:
    all_docs = []
    with tempfile.TemporaryDirectory() as tmp:
        for uploaded in uploaded_files:
            suffix = Path(uploaded.name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                continue
            target = Path(tmp) / Path(uploaded.name).name
            target.write_bytes(uploaded.getvalue())
            all_docs.extend(load_one_file(target))
    return all_docs
