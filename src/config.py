"""Configuration: secrets are read from the environment or local .env."""
import os
from dotenv import load_dotenv

load_dotenv()
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 100

def api_available():
    return bool(os.getenv("GOOGLE_API_KEY", "").strip())

def validate_config():
    if not api_available():
        raise ValueError("Set GOOGLE_API_KEY in .env or Streamlit Secrets to use Gemini.")
