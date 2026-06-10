from whoosh.index import open_dir
from whoosh.qparser import MultifieldParser, OrGroup
import re

INDEX_DIR = "../data/excel_index"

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

ix = open_dir(INDEX_DIR)

query_text = input("Enter search query: ")
query_text = clean_text(query_text)

with ix.searcher() as searcher:
    parser = MultifieldParser(
        ["question", "option_a", "option_b", "option_c", "option_d", "content"],
        schema=ix.schema,
        group=OrGroup
    )

    query = parser.parse(query_text)
    results = searcher.search(query, limit=10)

    print("\nResults found:", len(results))

    for r in results:
        print("\nID:", r["mcq_id"])
        print("Q:", r["question"])
        print("A:", r["option_a"])
        print("B:", r["option_b"])
        print("C:", r["option_c"])
        print("D:", r["option_d"])
        print("Answer:", r["answer"])
        print("Explanation:", r["explanation"][:300], "...")
