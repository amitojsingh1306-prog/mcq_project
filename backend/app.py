from pathlib import Path
import json
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from whoosh.index import open_dir
from whoosh.qparser import MultifieldParser, OrGroup
import random
import re

from validation_rag.batch_validate import batch_validate
from validation_rag.ingest_mcqs import ingest_mcqs

app = FastAPI()

INDEX_DIR = "data/excel_index"
ix = open_dir(INDEX_DIR)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOADS_DIR = PROJECT_ROOT / "uploads"
RESULTS_JSONL = PROJECT_ROOT / "validation_rag" / "reports" / "results.jsonl"
SUPPORTED_UPLOAD_EXTENSIONS = {".xlsx", ".csv", ".json"}

STOPWORDS = {
    "which", "what", "is", "are", "was", "were",
    "from", "only", "the", "a", "an", "of",
    "in", "on", "for", "to", "and"
}

class AnswerRequest(BaseModel):
    mcq_id: str
    selected_answer: str

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return " OR ".join(words)

def normalize_answer(ans):
    ans = str(ans).strip().upper()
    if ans.startswith("A"):
        return "A"
    if ans.startswith("B"):
        return "B"
    if ans.startswith("C"):
        return "C"
    if ans.startswith("D"):
        return "D"
    return ans

def safe_upload_path(filename: str) -> Path:
    original_name = Path(filename or "").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Please upload one of: {supported}.",
        )

    stem = Path(original_name).stem or "mcq-upload"
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", stem).strip(".-") or "mcq-upload"
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOADS_DIR / f"{safe_stem}-{uuid.uuid4().hex[:8]}{suffix}"

def validation_report_rows() -> list[dict]:
    if not RESULTS_JSONL.exists():
        return []

    rows = []
    with RESULTS_JSONL.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            verdict = str(row.get("verdict", "MEDICAL_UNCERTAIN")).upper()
            if verdict == "UNCERTAIN":
                verdict = "MEDICAL_UNCERTAIN"
            if verdict not in {"CORRECT", "INCORRECT", "MEDICAL_UNCERTAIN"}:
                verdict = "MEDICAL_UNCERTAIN"
            error = row.get("error")
            evidence = row.get("evidence", [])
            if isinstance(evidence, str):
                try:
                    evidence = json.loads(evidence)
                except json.JSONDecodeError:
                    evidence = []
            if not isinstance(evidence, list):
                evidence = []
            evidence_sources = row.get("evidence_sources", "")
            if not evidence_sources and evidence:
                evidence_sources = "; ".join(
                    f"{item.get('source')}#{item.get('chunk_id')}"
                    for item in evidence
                    if isinstance(item, dict)
                )
            reasoning = row.get("reasoning", "")
            if not evidence and not error and re.search(
                r"\b(provided|retrieved|trusted)\s+evidence\b|\bevidence\s+from\b|\bsupported\s+by\s+evidence\b",
                str(reasoning),
                re.I,
            ):
                reasoning = (
                    "No trusted evidence was retrieved for this MCQ, so the answer cannot be "
                    "validated from retrieved sources."
                )
            rows.append({
                "mcq_id": str(row.get("mcq_id", "")),
                "question": row.get("question", ""),
                "marked_answer": row.get("marked_answer"),
                "proposed_answer": row.get("proposed_answer"),
                "verdict": verdict,
                "confidence": row.get("confidence", 0.0),
                "reasoning": reasoning,
                "evidence_sources": evidence_sources,
                "evidence": evidence,
                "error": error,
                "status": "ERROR" if error else verdict,
            })
    return rows

def validation_summary(rows: list[dict]) -> dict:
    return {
        "total_validated": len(rows),
        "correct": sum(1 for row in rows if row["status"] == "CORRECT"),
        "incorrect": sum(1 for row in rows if row["status"] == "INCORRECT"),
        "uncertain": sum(1 for row in rows if row["status"] == "MEDICAL_UNCERTAIN"),
        "errors": sum(1 for row in rows if row["status"] == "ERROR"),
    }

@app.get("/")
def home():
    return {"status": "Medical MCQ API running"}

@app.post("/api/upload-and-validate")
async def upload_and_validate(file: UploadFile = File(...), limit: int = 20):
    if limit < 1:
        raise HTTPException(status_code=400, detail="limit must be at least 1.")

    upload_path = safe_upload_path(file.filename or "")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    upload_path.write_bytes(content)

    try:
        detected_mcqs = ingest_mcqs(upload_path)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read MCQs from uploaded file: {type(exc).__name__}: {exc}",
        ) from exc

    try:
        batch_validate(upload_path, limit=limit)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Validation failed for uploaded file: {type(exc).__name__}: {exc}",
        ) from exc

    rows = validation_report_rows()
    return {
        "source": "uploaded_file",
        "sheet": upload_path.name,
        "uploaded_filename": file.filename,
        "count": len(rows),
        "total_mcqs": len(detected_mcqs),
        "limit": limit,
        "summary": validation_summary(rows),
        "rows": rows,
    }

@app.get("/random-question")
def random_question():
    with ix.searcher() as searcher:
        total_docs = searcher.doc_count_all()

        while True:
            docnum = random.randint(0, total_docs - 1)
            mcq = searcher.stored_fields(docnum)

            answer = normalize_answer(mcq.get("answer", ""))

            if answer in {"A", "B", "C", "D"}:
                return {
                    "mcq_id": mcq["mcq_id"],
                    "question": mcq["question"],
                    "options": {
                        "A": mcq["option_a"],
                        "B": mcq["option_b"],
                        "C": mcq["option_c"],
                        "D": mcq["option_d"]
                    }
                }

@app.get("/search")
def search(q: str):
    query_text = clean_text(q)

    with ix.searcher() as searcher:
        parser = MultifieldParser(
            ["question", "option_a", "option_b", "option_c", "option_d", "content"],
            schema=ix.schema,
            group=OrGroup
        )

        query = parser.parse(query_text)
        results = searcher.search(query, limit=10)

        output = []

        for r in results:
            output.append({
                "mcq_id": r["mcq_id"],
                "question": r["question"],
                "options": {
                    "A": r["option_a"],
                    "B": r["option_b"],
                    "C": r["option_c"],
                    "D": r["option_d"]
                }
            })

        return {"query": q, "results": output}

@app.post("/check-answer")
def check_answer(req: AnswerRequest):
    selected = normalize_answer(req.selected_answer)

    with ix.searcher() as searcher:
        for docnum in range(searcher.doc_count_all()):
            mcq = searcher.stored_fields(docnum)

            if mcq["mcq_id"] == req.mcq_id:
                correct = normalize_answer(mcq["answer"])

                options = {
                    "A": mcq["option_a"],
                    "B": mcq["option_b"],
                    "C": mcq["option_c"],
                    "D": mcq["option_d"]
                }

                is_correct = selected == correct

                return {
                    "is_correct": is_correct,
                    "selected_answer": selected,
                    "selected_text": options.get(selected),
                    "correct_answer": correct,
                    "correct_text": options.get(correct),
                    "explanation": mcq["explanation"]
                }

    return {"error": "MCQ not found"}
