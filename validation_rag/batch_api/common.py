from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq


BATCH_API_DIR = Path(__file__).resolve().parent
VALIDATION_DIR = BATCH_API_DIR.parent
PROJECT_ROOT = VALIDATION_DIR.parent
REPORTS_DIR = VALIDATION_DIR / "reports"
BATCH_REPORTS_DIR = REPORTS_DIR / "batch_api"
BATCH_INPUT_DIR = BATCH_REPORTS_DIR / "inputs"
BATCH_OUTPUT_DIR = BATCH_REPORTS_DIR / "outputs"
MANIFEST_PATH = BATCH_REPORTS_DIR / "manifest.json"
JOBS_PATH = BATCH_REPORTS_DIR / "jobs.json"
METADATA_PATH = BATCH_REPORTS_DIR / "request_metadata.jsonl"
RESULTS_JSONL_PATH = REPORTS_DIR / "results.jsonl"
RESULTS_CSV_PATH = REPORTS_DIR / "results.csv"


def ensure_import_path() -> None:
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def ensure_dirs() -> None:
    BATCH_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_groq_client() -> Groq:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in the project-root .env file.")
    return Groq(api_key=api_key)


def object_to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "to_json"):
        return json.loads(value.to_json())
    return json.loads(json.dumps(value, default=str))


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
