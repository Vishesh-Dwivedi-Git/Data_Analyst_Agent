import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv()



DB_PATH = ROOT / "data" / "chinook.db"
#MODEL = os.getenv("MODEL", "openai:gpt-4.1-mini")
BASE_URL = os.environ["base_url"]   # KeyError at startup if missing
API_KEY = os.environ["api_key"]
MODEL = os.getenv("MODEL", "gpt-4.1-mini")
MEMORY_DB_PATH = ROOT / "data" / "memory.db"

