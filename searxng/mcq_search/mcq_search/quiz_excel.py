
from whoosh.index import open_dir
from whoosh.qparser import MultifieldParser, OrGroup
import re

INDEX_DIR = "excel_index"

STOPWORDS = {
    "which", "what", "is", "are", "was", "were",
    "from", "only", "the", "a", "an", "of",
    "in", "on", "for", "to", "and"
}

LETTERS = ["A", "B", "C", "D"]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return " OR ".join(words)

def option_to_letter(option):
    option = option.strip().upper()
    if option in {"A", "B", "C", "D"}:
        return option
    return None

ix = open_dir(INDEX_DIR)

query_text = input("Search question/topic: ")
query_text = clean_text(query_text)

with ix.searcher() as searcher:
    parser = MultifieldParser(
        ["question", "option_a", "option_b", "option_c", "option_d", "content"],
        schema=ix.schema,
        group=OrGroup
    )

    query = parser.parse(query_text)
    results = searcher.search(query, limit=1)

    if len(results) == 0:
        print("No matching MCQ found.")
        exit()

    mcq = results[0]

    options = {
        "A": mcq["option_a"],
        "B": mcq["option_b"],
        "C": mcq["option_c"],
        "D": mcq["option_d"],
    }

    correct_answer = str(mcq["answer"]).strip().upper()
    explanation = str(mcq["explanation"]).strip()

    print("\nQuestion:")
    print(mcq["question"])

    print("\nOptions:")
    print("A.", options["A"])
    print("B.", options["B"])
    print("C.", options["C"])
    print("D.", options["D"])

    user_answer = input("\nEnter your answer (A/B/C/D): ")
    user_answer = option_to_letter(user_answer)

    if user_answer is None:
        print("Invalid option. Please enter A, B, C, or D.")
        exit()

    if user_answer == correct_answer:
        print("\nCorrect ✅")
        print("\nExplanation:")
        print(explanation)
    else:
        print("\nIncorrect ❌")
        print("Your answer:", user_answer, "-", options[user_answer])
        print("Correct answer:", correct_answer, "-", options[correct_answer])

        print("\nWhy your answer is wrong:")
        print(explanation)

        print("\nWhat to remember:")
        print("Review the explanation and compare why the correct option fits better than the selected option.")
