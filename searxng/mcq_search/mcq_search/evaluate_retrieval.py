from datasets import load_dataset
from whoosh.index import open_dir
from whoosh.qparser import QueryParser
import random
import time
import re

ix = open_dir("indexdir")

dataset = load_dataset("openlifescienceai/medmcqa")
train = dataset["train"]

sample_size = 10000
random.seed(42)
sample_ids = random.sample(range(len(train)), sample_size)

hits_at_1 = 0
hits_at_5 = 0
hits_at_10 = 0
skipped = 0

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = text.split()
    return " ".join(words[:5])

start_time = time.time()

with ix.searcher() as searcher:
    parser = QueryParser("question", schema=ix.schema)

    for i, true_id in enumerate(sample_ids):
        print(f"Processed {i}/{sample_size}")

        q = clean_text(train[true_id]["question"])

        if not q.strip():
            skipped += 1
            continue

        if i == 55:
            print("Skipping slow query at index 55:", q)
            skipped += 1
            continue

        query = parser.parse(q)
        results = searcher.search(query, limit=10, terms=False)

        retrieved_ids = [int(r["mcq_id"]) for r in results]

        if true_id in retrieved_ids[:1]:
            hits_at_1 += 1
        if true_id in retrieved_ids[:5]:
            hits_at_5 += 1
        if true_id in retrieved_ids[:10]:
            hits_at_10 += 1

valid = sample_size - skipped

print("Sample size:", sample_size)
print("Valid searches:", valid)
print("Skipped:", skipped)

if valid > 0:
    print("Recall@1:", hits_at_1 / valid)
    print("Recall@5:", hits_at_5 / valid)
    print("Recall@10:", hits_at_10 / valid)

print("Time taken:", round(time.time() - start_time, 2), "seconds")
