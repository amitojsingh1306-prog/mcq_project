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

def option_to_index(option):
    option = option.strip().upper()
    mapping = {
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3
    }
    return mapping.get(option)

query_text = input("Search question/topic: ")
query_text = clean_text(query_text)

with ix.searcher() as searcher:
    parser = MultifieldParser(
        ["question", "opa", "opb", "opc", "opd", "content"],
        schema=ix.schema,
        group=OrGroup
    )

    query = parser.parse(query_text)
    results = searcher.search(query, limit=1)

    if len(results) == 0:
        print("No matching MCQ found.")
        exit()

    mcq = results[0]

    print("\nQuestion:")
    print(mcq["question"])

    print("\nOptions:")
    print("A.", mcq["opa"])
    print("B.", mcq["opb"])
    print("C.", mcq["opc"])
    print("D.", mcq["opd"])

    user_answer = input("\nEnter your answer (A/B/C/D): ")
    user_index = option_to_index(user_answer)

    if user_index is None:
        print("Invalid option. Please enter A, B, C, or D.")
        exit()

    correct_index = int(mcq["cop"])

    if user_index == correct_index:
        print("\nCorrect ✅")
    else:
        options = [mcq["opa"], mcq["opb"], mcq["opc"], mcq["opd"]]
        correct_letter = ["A", "B", "C", "D"][correct_index]

        print("\nIncorrect ❌")
        print("Your answer:", user_answer.upper(), "-", options[user_index])
        print("Correct answer:", correct_letter, "-", options[correct_index])

        print("\nWhy your answer is wrong:")
        print(
            "The selected option does not match the correct answer stored for this MCQ."
        )

        print("\nWhy the correct answer is right:")
        print(
            "Use the explanation field from the dataset here. "
            "For MedMCQA, explanation support can be added if we store the exp column during indexing."
        )
