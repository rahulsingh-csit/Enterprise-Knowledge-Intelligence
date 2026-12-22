"""Reproducible, measured demo checks; no model-judged scores are fabricated."""
import time
import pandas as pd
from src.demo import sample_data, sample_documents, EXAMPLES
from src.vector_store import build_vector_store
from src.analytics_agent import run_sql
from src.rag import answer_question
import re

def evaluate_demo(use_ai=False):
    start = time.perf_counter()
    df = sample_data()
    kb, count = build_vector_store(sample_documents(), use_ai=use_ai)
    rows = []
    questions = [
        ("What is the manual review threshold?", "50,000"),
        ("How soon should customers submit claims?", "30 calendar days"),
        ("When are complete claims reviewed?", "five business days"),
        ("What happens with missing documents?", "Pending"),
    ]
    for q, phrase in questions:
        t = time.perf_counter()
        docs = kb.similarity_search(q, k=3)
        ranks = [i for i, d in enumerate(docs, 1) if phrase.lower() in d.page_content.lower()]
        rows.append({"test": q, "type": "Retrieval hit@3", "passed": bool(ranks),
                     "expected": phrase, "observed": f"rank {ranks[0]}" if ranks else "not found",
                     "ms": round((time.perf_counter()-t)*1000, 1)})
    checks = [
        ("Average claim amount", 50500.0, lambda d: d.iloc[0,0]),
        ("Total claims by region", "North", lambda d: d.iloc[0,0]),
        ("Monthly claim trend", "2026-04", lambda d: d.iloc[-1,0]),
        ("Claims by status", 10, lambda d: int(d.iloc[:,1].sum())),
        ("Claims above review threshold", 4, lambda d: len(d)),
        ("Regional ranking (window function)", 1, lambda d: d.iloc[0,2]),
    ]
    for name, expected, extract in checks:
        t = time.perf_counter()
        table, _ = run_sql(df, EXAMPLES[name])
        observed = extract(table)
        rows.append({"test": name, "type": "SQL correctness", "passed": bool(observed == expected),
                     "expected": str(expected), "observed": str(observed),
                     "ms": round((time.perf_counter()-t)*1000, 1)})
    return pd.DataFrame(rows), round(time.perf_counter()-start, 3)

def evaluate_generated_answers():
    """Optional Gemini run with transparent, narrow checks, not faithfulness scoring."""
    kb, _ = build_vector_store(sample_documents(), use_ai=True)
    checks = [
        ("How many days does a customer have to submit a claim?", ("30", "thirty")),
        ("What is the manual review claim threshold in INR?", ("50,000", "50000")),
        ("How many business days for review after complete documents?", ("five", "5")),
    ]
    rows = []
    for question, alternatives in checks:
        start = time.perf_counter()
        result = answer_question(kb, question, use_ai=True)
        answer = result["answer"]
        # Reference phrase coverage is deliberately a smoke test rather than a semantic grade.
        phrase_present = any(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", answer, re.I)
                             for value in alternatives)
        citation_present = bool(re.search(r"\[Source\s+\d+\]", answer))
        valid_citations = citation_present and not result["invalid_citations"]
        rows.append({"question": question, "reference_phrase_present": phrase_present,
                     "citation_indices_valid": valid_citations, "elapsed_s": round(time.perf_counter()-start, 2),
                     "answer": answer})
    return pd.DataFrame(rows)
