from fastapi import FastAPI
from pydantic import BaseModel
from whoosh.index import open_dir
from whoosh.qparser import MultifieldParser, OrGroup
import random
import re

app = FastAPI()

INDEX_DIR = "data/excel_index"
ix = open_dir(INDEX_DIR)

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

@app.get("/")
def home():
    return {"status": "Medical MCQ API running"}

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
