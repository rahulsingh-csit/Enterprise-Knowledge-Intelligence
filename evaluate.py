"""Run deterministic sample checks, optionally with Gemini embeddings."""
import argparse
from src.evaluation import evaluate_demo

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ai", action="store_true", help="Use Gemini/FAISS hybrid retrieval (uses API quota).")
    args = parser.parse_args()
    report, seconds = evaluate_demo(args.ai)
    print(report.to_string(index=False))
    print(f"Passed {int(report.passed.sum())}/{len(report)} checks in {seconds}s.")
    raise SystemExit(0 if report.passed.all() else 1)
