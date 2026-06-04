"""
config.py
Centralised configuration – reads .env and exposes typed settings.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", DATA_DIR / "chroma_db"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", DATA_DIR / "reports"))
UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", DATA_DIR / "uploads"))

# Create directories if they don't exist
for _dir in [CHROMA_PERSIST_DIR, REPORTS_DIR, UPLOADS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── API Keys & Endpoints ───────────────────────────────────────────────────
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "") # e.g. https://api.groq.com/openai/v1 or http://localhost:11434/v1
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

# ── Model names ────────────────────────────────────────────────────────────
PLANNER_MODEL: str = os.getenv("PLANNER_MODEL", "llama-3.1-8b-instant")
EXECUTOR_MODEL: str = os.getenv("EXECUTOR_MODEL", "llama-3.1-8b-instant")
SUMMARIZER_MODEL: str = os.getenv("SUMMARIZER_MODEL", "llama-3.1-8b-instant")
REPORTER_MODEL: str = os.getenv("REPORTER_MODEL", "llama-3.1-8b-instant")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ── Agent knobs ────────────────────────────────────────────────────────────
MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", 5))
MAX_TASKS_PER_PLAN: int = int(os.getenv("MAX_TASKS_PER_PLAN", 8))
MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", 3))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 50))

def validate():
    """Raise early if critical config is missing."""
    if not LLM_API_KEY and not LLM_BASE_URL:
        raise EnvironmentError(
            "Neither LLM_API_KEY nor LLM_BASE_URL is set. Please configure at least one in your .env file."
        )
