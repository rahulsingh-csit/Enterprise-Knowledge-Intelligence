import importlib.util
import io
import unittest
from types import SimpleNamespace
import pandas as pd

from src.ai import extract_response_text, parse_json
from src.analytics_agent import (read_dataset, clean_dataset, get_dataset_profile,
                                 run_sql, analyze_question, export_csv)
from src.demo import sample_data, sample_documents, EXAMPLES
from src.document_loader import read_document
from src.rag import answer_question
from src.vector_store import build_vector_store
from src.workflow import choose_route, build_workflow
from src.evaluation import evaluate_demo

class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.df = sample_data()

    def test_csv(self):
        df = read_dataset("test.csv", b"Name,Amount\nA,12\nB,20\n")
        self.assertEqual(df.Amount.sum(), 32)

    def test_xlsx(self):
        buffer = io.BytesIO()
        self.df.to_excel(buffer, index=False)
        result = read_dataset("test.xlsx", buffer.getvalue())
        self.assertEqual(len(result), 10)

    def test_clean_text_and_empty(self):
        df = clean_dataset(pd.DataFrame({"x": [" abc ","  "], "y":[None,None]}))
        self.assertEqual(df.to_dict("records"), [{"x":"abc"}])

    def test_text_only_profile(self):
        self.assertEqual(get_dataset_profile(pd.DataFrame({"region":["North","South"]})).iloc[0]["unique"], 2)

    def test_average(self):
        result, truncated = run_sql(self.df, EXAMPLES["Average claim amount"])
        self.assertEqual(result.iloc[0,0], 50500)
        self.assertFalse(truncated)

    def test_window(self):
        result, _ = run_sql(self.df, EXAMPLES["Regional ranking (window function)"])
        self.assertEqual(result.iloc[0].tolist(), ["North",170000,1])

    def test_truncation(self):
        result, truncated = run_sql(self.df, "SELECT * FROM dataset", max_result_rows=3)
        self.assertEqual(len(result), 3)
        self.assertTrue(truncated)

    def test_reject_modifications(self):
        for sql in ["DELETE FROM dataset", "DROP TABLE dataset", "UPDATE dataset SET Region='X'",
                    "CREATE TABLE x(id)", "PRAGMA table_info(dataset)", "ATTACH DATABASE ':memory:' AS x",
                    "SELECT * FROM sqlite_master", "SELECT load_extension('anything')",
                    "SELECT * FROM dataset; DELETE FROM dataset"]:
            with self.subTest(sql=sql):
                with self.assertRaises(ValueError):
                    run_sql(self.df, sql)

    def test_cte(self):
        result, _ = run_sql(self.df, "WITH q AS (SELECT Region FROM dataset) SELECT COUNT(*) FROM q")
        self.assertEqual(result.iloc[0,0], 10)

    def test_planner_injection_rejected(self):
        with self.assertRaises(ValueError):
            analyze_question(self.df, "delete records", call=lambda *_: '{"sql":"DELETE FROM dataset"}')

    def test_ai_plan(self):
        result = analyze_question(self.df, "average", call=lambda *_:
                                  '{"sql":"SELECT AVG(ClaimAmount) AS average FROM dataset","chart":"none"}')
        self.assertEqual(result["result"].iloc[0,0], 50500)

    def test_export_formula(self):
        self.assertIn("'=1+1", export_csv(pd.DataFrame({"a":["=1+1"]})).decode("utf-8-sig"))

class DocumentTests(unittest.TestCase):
    def test_structured_text(self):
        response = SimpleNamespace(content=[{"type":"text","text":"Answer","extras":{"signature":"SECRET"}}, {"type":"thought","text":"ignore"}])
        self.assertEqual(extract_response_text(response), "Answer")

    def test_json_code_fences(self):
        self.assertEqual(parse_json("```json\n{\"x\":1}\n```"), {"x":1})

    def test_txt(self):
        docs = read_document("example.txt", b"Test content")
        self.assertEqual(docs[0].metadata["page"], 1)

    def test_docx(self):
        from docx import Document
        d = Document()
        d.add_paragraph("Claim manual review.")
        buf = io.BytesIO()
        d.save(buf)
        self.assertIn("manual review", read_document("test.docx", buf.getvalue())[0].page_content)

    def test_local_retrieval(self):
        kb, _ = build_vector_store(sample_documents(), False)
        result = answer_question(kb, "manual review threshold", use_ai=False)
        self.assertIn("50,000", result["answer"])
        self.assertTrue(result["sources"])

    def test_followup_rewrite(self):
        kb, _ = build_vector_store(sample_documents(), False)
        responses = iter(["What is the claims review threshold?", "INR 50,000 [Source 1]"])
        result = answer_question(kb, "What is its threshold?",
                                 [{"role":"user","content":"How does review work?"}],
                                 call=lambda *_: next(responses))
        self.assertIn("claims review", result["standalone_question"])
        self.assertEqual(result["invalid_citations"], [])

    def test_invalid_citations(self):
        kb, _ = build_vector_store(sample_documents(), False)
        result = answer_question(kb, "threshold", call=lambda *_: "Answer [Source 99]")
        self.assertEqual(result["invalid_citations"], [99])

    def test_offline_disables_semantic(self):
        kb, _ = build_vector_store(sample_documents(), False)
        class NoCalls:
            def similarity_search(self, *args, **kwargs):
                raise AssertionError("Offline mode must not use API.")
        kb.semantic = NoCalls()
        self.assertTrue(answer_question(kb,"manual review threshold",use_ai=False)["sources"])

class WorkflowTests(unittest.TestCase):
    def test_router(self):
        self.assertEqual(choose_route({"mode":"auto","knowledge":object(),"dataframe":None}), "documents")
        self.assertEqual(choose_route({"mode":"auto","knowledge":object(),"dataframe":sample_data(),"use_ai":True,"question":"both"}, lambda *_:'{"route":"both"}'), "both")

    @unittest.skipUnless(importlib.util.find_spec("langgraph"), "LangGraph not installed")
    def test_graph_both(self):
        kb, _ = build_vector_store(sample_documents(), False)
        responses = iter(["Threshold is INR 50,000 [Source 1]",
                          '{"sql":"SELECT COUNT(*) AS n FROM dataset WHERE ClaimAmount > 50000"}',
                          "Four claims exceed the threshold."])
        out = build_workflow(call=lambda *_:next(responses)).invoke(
            {"question":"threshold and claims above it","mode":"both","use_ai":True,
             "knowledge":kb,"dataframe":sample_data(),"trace":[]})
        self.assertEqual(out["analytics"]["result"].iloc[0,0],4)
        self.assertEqual(len(out["trace"]),4)

    def test_demo_checks(self):
        table, _ = evaluate_demo()
        self.assertTrue(table.passed.all())

if __name__ == "__main__":
    unittest.main()
