from whoosh.index import open_dir
from whoosh.qparser import MultifieldParser, OrGroup
import re

ix = open_dir("indexdir")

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

query_text = input("Enter question/search query: ")
query_text = clean_text(query_text)

print("Parsed query text:", query_text)

with ix.searcher() as searcher:
    parser = MultifieldParser(
        ["question", "opa", "opb", "opc", "opd"],
        schema=ix.schema,
        group=OrGroup
    )

    query = parser.parse(query_text)
    print("Whoosh query:", query)

    results = searcher.search(query, limit=10)

    print("Results found:", len(results))

    for r in results:
        print("\nID:", r["mcq_id"])
        print("Q:", r["question"])
        print("A:", r["opa"])
        print("B:", r["opb"])
        print("C:", r["opc"])
        print("D:", r["opd"])
        print("Correct:", r["cop"])
