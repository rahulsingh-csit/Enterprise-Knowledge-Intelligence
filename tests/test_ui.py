"""Presentation safety and configuration tests; actual UI test runs when installed."""
import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from src.ui import hero_html, kpis_html, header_html, feature_html, stylesheet_html
try:
    import tomllib
except ImportError:  # project recommends Python 3.11+
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]

class PresentationTests(unittest.TestCase):
    def test_html_escapes_dataset_names_and_labels(self):
        unsafe = '<script>alert("x")</script>'
        result = kpis_html([("Rows", 12, unsafe, "▥", "blue")])
        self.assertNotIn("<script>", result)
        self.assertIn("&lt;script&gt;", result)

    def test_header_escaping(self):
        self.assertIn("&lt;test&gt;", header_html("<test>", "Details", "✦"))

    def test_theme_independent_hero(self):
        self.assertIn("Gemini AI enabled", hero_html(True))
        self.assertIn("Local workspace", hero_html(False))

    def test_responsive_styles_present(self):
        css = stylesheet_html()
        self.assertIn("@media(max-width: 640px)", css)
        self.assertIn("@media(max-width: 360px)", css)
        self.assertIn("prefers-reduced-motion", css)
        self.assertIn("min-width:0", css)

    @unittest.skipUnless(tomllib, "TOML parser requires Python 3.11")
    def test_both_native_themes_and_widget_colors(self):
        config = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
        light, dark = config["theme"]["light"], config["theme"]["dark"]
        self.assertNotEqual(light["backgroundColor"], dark["backgroundColor"])
        self.assertIn("sidebar", light)
        self.assertIn("sidebar", dark)
        self.assertEqual(len(light["chartCategoricalColors"]), 10)
        self.assertEqual(len(dark["chartCategoricalColors"]), 10)

@unittest.skipUnless(importlib.util.find_spec("streamlit") and importlib.util.find_spec("plotly"),
                     "Streamlit and Plotly not installed")
class StreamlitSmokeTests(unittest.TestCase):
    def test_navigation_demo_and_sql_editor(self):
        from streamlit.testing.v1 import AppTest
        # Offline smoke test never invokes external model APIs.
        with patch("src.config.api_available", return_value=False):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
            app.run()
            self.assertEqual(len(app.exception), 0)
            app.button(key="overview_demo").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state["dataset_name"], "sample_claims.csv")
            app.button(key="open_Data Analytics").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state["workspace_page"], "Data Analytics")
            self.assertEqual(len(app.session_state["dataframe"]), 10)

if __name__ == "__main__":
    unittest.main()
