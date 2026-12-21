"""Project-wide settings read from the environment or .env."""

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
SAUDI_TIME = timezone(timedelta(hours=3))  # no daylight saving time


def load_env():
    load_dotenv(ROOT / ".env")  # does not override variables already set


def today():
    """REFERENCE_DATE (YYYY-MM-DD) if set, otherwise today's date in Saudi Arabia."""
    load_env()
    fixed = os.environ.get("REFERENCE_DATE")
    return date.fromisoformat(fixed) if fixed else datetime.now(SAUDI_TIME).date()


def gemini_api_key():
    load_env()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env (see .env.example).")
    return key
