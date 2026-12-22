"""In-memory hybrid search with a transparent offline lexical mode."""
from collections import Counter
import math
import re
from src.config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, validate_config
from src.document_loader import Document

def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", text.lower())

def chunks_from_docs(documents):
    chunks = []
    for doc in documents:
        text = doc.page_content
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
                if boundary > start:
                    end = boundary
            content = text[start:end].strip()
            if content:
                chunks.append(Document(content, {**doc.metadata, "chunk_id": len(chunks)}))
            if end == len(text):
                break
            start = max(start + 1, end - CHUNK_OVERLAP)
    if not chunks:
        raise ValueError("No readable document chunks found.")
    if len(chunks) > 3000:
        raise ValueError("Knowledge base exceeds 3,000 chunks. Upload fewer documents.")
    return chunks

class KnowledgeBase:
    def __init__(self, chunks, semantic=None):
        self.chunks = chunks
        self.semantic = semantic
        self.tokens = [Counter(tokenize(d.page_content)) for d in chunks]
        self.df = Counter(word for counts in self.tokens for word in counts)

    def lexical_search(self, question, k=8):
        query = set(tokenize(question))
        scored = []
        for idx, counts in enumerate(self.tokens):
            score = sum((1 + math.log(counts[w])) *
                        math.log(1 + len(self.tokens) / self.df[w])
                        for w in query if counts[w])
            if score:
                scored.append((score, idx))
        return [idx for _, idx in sorted(scored, key=lambda x: (-x[0], x[1]))[:k]]

    def similarity_search(self, question, k=4, use_semantic=True):
        lexical = self.lexical_search(question, k * 2)
        if self.semantic is None or not use_semantic:
            return [self.chunks[i] for i in lexical[:k]]
        semantic = [doc.metadata["chunk_id"] for doc in
                    self.semantic.similarity_search(question, k=min(k * 2, len(self.chunks)))]
        scores = Counter()
        for rankings in (lexical, semantic):
            for rank, idx in enumerate(rankings, 1):
                scores[idx] += 1 / (60 + rank)
        return [self.chunks[i] for i, _ in scores.most_common(k)]

def build_vector_store(documents, use_ai=True):
    chunks = chunks_from_docs(documents)
    semantic = None
    if use_ai:
        validate_config()
        from langchain_community.vectorstores import FAISS
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain_core.documents import Document as LCDocument
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        semantic = FAISS.from_documents(
            [LCDocument(page_content=d.page_content, metadata=d.metadata) for d in chunks],
            embeddings
        )
    return KnowledgeBase(chunks, semantic), len(chunks)
