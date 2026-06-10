from flask import Flask, request, jsonify
from whoosh.index import open_dir
from whoosh.qparser import MultifieldParser, OrGroup
import re

app = Flask(__name__)

INDEX_DIR = "data/excel_index"
ix = open_dir(INDEX_DIR)

STOPWORDS = {
    "which", "what", "is", "are", "was", "were",
    "from", "only", "the", "a", "an", "of",
    "in", "on", "for", "to", "and"
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return " OR ".join(words)

@app.route("/search")
def search():
    raw_query = request.args.get("q", "")
    query_text = clean_text(raw_query)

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
                "title": r["question"],
                "content": r["explanation"],
                "url": "mcq://" + r["mcq_id"],
                "mcq_id": r["mcq_id"],
                "question": r["question"],
                "options": {
                    "A": r["option_a"],
                    "B": r["option_b"],
                    "C": r["option_c"],
                    "D": r["option_d"]
                },
                "answer": r["answer"],
                "explanation": r["explanation"]
            })

        return jsonify({"query": raw_query, "results": output})

@app.route("/")
def home():
    return jsonify({"status": "MCQ API running"})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
