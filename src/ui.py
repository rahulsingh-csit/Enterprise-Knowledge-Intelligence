"""Reusable, escaped UI fragments. Native Streamlit controls stay theme-aware."""
from html import escape
from pathlib import Path

CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "styles.css"

COLORS = {"purple": "#7c3aed", "blue": "#2563eb", "teal": "#0d9488", "amber": "#d97706"}

def _color(name):
    return COLORS.get(name, COLORS["purple"])

def _safe(value):
    return escape(str(value), quote=True)

def stylesheet_html():
    return "<style>" + CSS_PATH.read_text(encoding="utf-8") + "</style>"

def brand_html():
    return """<div class="ki-brand">
    <div class="ki-brand-mark" aria-hidden="true">✦</div>
    <div><div class="ki-brand-name">Knowledge<br>Intelligence</div>
    <div class="ki-brand-subtitle">AI &amp; analytics workspace</div></div>
    </div>"""

def label_html(text):
    return f'<div class="ki-aside-label">{_safe(text)}</div>'

def hero_html(ai_enabled):
    status = "Gemini AI enabled" if ai_enabled else "Local workspace"
    return f"""<section class="ki-hero">
    <span class="ki-tag">{status}</span>
    <h1>Enterprise Knowledge<br>Intelligence</h1>
    <p>Ask your documents, explore your data and combine both into evidence-backed business insights.</p>
    </section>"""

def header_html(title, description, icon, accent="purple"):
    return f"""<header class="ki-page-head" style="--ki-accent:{_color(accent)}">
    <div class="ki-page-icon" aria-hidden="true">{_safe(icon)}</div>
    <div><h1>{_safe(title)}</h1><p>{_safe(description)}</p></div></header>"""

def kpis_html(metrics):
    """Each metric: (label, value, detail, icon, accent)."""
    cards = []
    for label, value, note, icon, accent in metrics:
        cards.append(f"""<article class="ki-kpi" style="--ki-accent:{_color(accent)}">
        <div class="ki-kpi-top"><span class="ki-kpi-label">{_safe(label)}</span>
        <span class="ki-kpi-icon" aria-hidden="true">{_safe(icon)}</span></div>
        <div class="ki-kpi-value">{_safe(value)}</div>
        <div class="ki-kpi-detail">{_safe(note)}</div></article>""")
    return '<div class="ki-kpis">' + "".join(cards) + "</div>"

def feature_html(title, description, icon, accent):
    return f"""<div class="ki-feature" style="--ki-accent:{_color(accent)}">
    <div class="ki-feature-icon" aria-hidden="true">{_safe(icon)}</div>
    <h3>{_safe(title)}</h3><p>{_safe(description)}</p></div>"""

def status_html(ai_enabled):
    return ('<div class="ki-status-line"><span class="ki-dot' +
            ('' if ai_enabled else ' offline') + '"></span>' +
            ('Gemini enabled' if ai_enabled else 'Offline mode') + '</div>')

def workflow_html():
    return """<div class="ki-flow">
      <div style="--ki-accent:#7c3aed"><strong>1. Route</strong><span>Choose the relevant tool for the question.</span></div>
      <div style="--ki-accent:#2563eb"><strong>2. Retrieve &amp; analyze</strong><span>Find document evidence and execute read-only SQL.</span></div>
      <div style="--ki-accent:#0d9488"><strong>3. Assemble</strong><span>Review combined evidence, tables and citations.</span></div>
      </div>"""
