import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'pricing_engine.db'}")
TARGET_MARKET_URL = os.getenv("TARGET_MARKET_URL", "https://example.com/listings")
DEFAULT_MIN_MARGIN_PCT = float(os.getenv("DEFAULT_MIN_MARGIN_PCT", "0.18"))
MAX_DAILY_PRICE_CHANGE_PCT = float(os.getenv("MAX_DAILY_PRICE_CHANGE_PCT", "0.25"))


def get_engine():
    connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
    return create_engine(DATABASE_URL, connect_args=connect_args, future=True)
