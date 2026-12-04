"""Simple retrieval smoke test; customize questions and expected keywords."""
import json
from pathlib import Path
from src.vector_store import load_vector_store

def main():
    store = load_vector_store()
    if store is None:
        raise SystemExit("No FAISS index. Run the app and process documents first.")
    cases = json.loads(Path("tests/evaluation_questions.json").read_text(encoding="utf-8"))
    hits = 0
    for case in cases:
        docs = store.similarity_search(case["question"], k=4)
        combined = " ".join(d.page_content.lower() for d in docs)
        expected = [word.lower() for word in case.get("expected_keywords", [])]
        passed = bool(docs) and (not expected or any(word in combined for word in expected))
        hits += int(passed)
        print(f"{'PASS' if passed else 'CHECK'} | {case['question']}")
    print(f"Retrieval smoke-test hit rate: {hits}/{len(cases)}")
    print("This is a basic smoke test, not a formal RAG benchmark.")

if __name__ == "__main__":
    main()
