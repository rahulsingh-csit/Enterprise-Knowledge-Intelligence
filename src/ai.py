"""Single place for model calls and structured Gemini responses."""
import json
import re
from src.config import CHAT_MODEL, validate_config

def extract_response_text(response):
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "\n".join(parts).strip()
    return ""

def parse_json(text):
    text = text.strip()
    text = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", text, flags=re.I)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Expected a single JSON object.")
    return result

def ask(system, prompt):
    validate_config()
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import SystemMessage, HumanMessage
    model = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0, max_retries=1, timeout=60)
    answer = extract_response_text(model.invoke([
        SystemMessage(content=system), HumanMessage(content=prompt)
    ]))
    if not answer:
        raise ValueError("The model returned no readable text.")
    return answer
