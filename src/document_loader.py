"""Extract text without saving or loading untrusted serialized files."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from src.config import MAX_UPLOAD_BYTES

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

@dataclass
class Document:
    page_content: str
    metadata: dict

def read_document(name, data):
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Each document must be at most 10 MB.")
    name = Path(name).name
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        if len(reader.pages) > 200:
            raise ValueError("PDF must contain at most 200 pages.")
        pages = [p.extract_text() or "" for p in reader.pages]
    elif suffix == ".docx":
        from docx import Document as WordDocument
        word = WordDocument(BytesIO(data))
        pages = ["\n".join([p.text for p in word.paragraphs] + [
            "\n".join(" | ".join(c.text for c in row.cells) for row in t.rows)
            for t in word.tables
        ])]
    elif suffix in {".txt", ".md"}:
        pages = [data.decode("utf-8-sig")]
    else:
        raise ValueError("Unsupported document type.")
    return [Document(text.strip(), {"source": name, "page": i})
            for i, text in enumerate(pages, 1) if text.strip()]

def load_uploaded_files(files):
    if len(files) > 10:
        raise ValueError("Upload at most 10 documents.")
    docs = []
    for f in files:
        docs.extend(read_document(f.name, f.getvalue()))
    if not docs:
        raise ValueError("No readable text found. Scanned PDFs require OCR, not included.")
    return docs

def load_one_file(path):
    path = Path(path)
    return read_document(path.name, path.read_bytes())
