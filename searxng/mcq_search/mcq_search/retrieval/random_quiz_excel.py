from whoosh.index import open_dir
import random
import re

INDEX_DIR = "../data/excel_index"

def option_to_letter(option):
    option = option.strip().upper()
    return option if option in {"A", "B", "C", "D"} else None

def normalize_answer(raw_answer):
    ans = str(raw_answer).strip().upper()

    ans = re.sub(r"[^A-Z0-9\s]", " ", ans)
    ans = " ".join(ans.split())

    if ans == "1":
        return "A"
    if ans == "2":
        return "B"
    if ans == "3":
        return "C"
    if ans == "4":
        return "D"

    if ans.startswith("A") or "OPTION A" in ans:
        return "A"
    if ans.startswith("B") or "OPTION B" in ans:
        return "B"
    if ans.startswith("C") or "OPTION C" in ans:
        return "C"
    if ans.startswith("D") or "OPTION D" in ans:
        return "D"

    return None

ix = open_dir(INDEX_DIR)

try:
    num_questions = int(input("How many questions do you want? ") or 10)
except:
    num_questions = 10

score = 0
attempted = 0
wrong_questions = []
skipped = 0

with ix.searcher() as searcher:
    total_docs = searcher.doc_count_all()
    doc_nums = list(range(total_docs))
    random.shuffle(doc_nums)

    q_no = 1

    for docnum in doc_nums:
        if q_no > num_questions:
            break

        try:
            mcq = searcher.stored_fields(docnum)

            question = str(mcq.get("question", "")).strip()

            options = {
                "A": str(mcq.get("option_a", "")).strip(),
                "B": str(mcq.get("option_b", "")).strip(),
                "C": str(mcq.get("option_c", "")).strip(),
                "D": str(mcq.get("option_d", "")).strip(),
            }

            correct_answer = normalize_answer(mcq.get("answer", ""))

            if not question:
                skipped += 1
                continue

            if correct_answer not in {"A", "B", "C", "D"}:
                skipped += 1
                continue

            if any(options[k] == "" or options[k].lower() == "nan" for k in options):
                skipped += 1
                continue

            explanation = str(
                mcq.get("explanation", "No explanation available.")
            ).strip()

            if not explanation or explanation.lower() == "nan":
                explanation = "No explanation available."

            print("\n" + "=" * 60)
            print(f"Question {q_no}/{num_questions}")
            print("=" * 60)

            print("\nQuestion:")
            print(question)

            print("\nOptions:")
            print("A.", options["A"])
            print("B.", options["B"])
            print("C.", options["C"])
            print("D.", options["D"])

            user_answer = input("\nEnter your answer (A/B/C/D) or Q to quit: ")

            if user_answer.strip().upper() == "Q":
                break

            user_answer = option_to_letter(user_answer)

            if user_answer is None:
                print("Invalid option. This question will not be counted.")
                continue

            attempted += 1

            if user_answer == correct_answer:
                score += 1
                print("\nCorrect ✅")
                print("\nExplanation:")
                print(explanation)
            else:
                print("\nIncorrect ❌")
                print("Your answer:", user_answer, "-", options[user_answer])
                print("Correct answer:", correct_answer, "-", options[correct_answer])

                print("\nExplanation:")
                print(explanation)

                wrong_questions.append({
                    "question": question,
                    "your_answer": user_answer,
                    "correct_answer": correct_answer,
                    "explanation": explanation
                })

            q_no += 1

        except Exception as e:
            skipped += 1
            print("Skipping broken question:", e)
            continue

print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)

print("Requested questions:", num_questions)
print("Attempted:", attempted)
print("Correct:", score)
print("Incorrect:", attempted - score)
print("Skipped:", skipped)

if attempted > 0:
    accuracy = (score / attempted) * 100
    print("Accuracy:", round(accuracy, 2), "%")

if wrong_questions:
    print("\nWrong Questions Review:")

    for i, item in enumerate(wrong_questions, start=1):
        print("\n" + "-" * 60)
        print(f"Wrong Question {i}")
        print("Q:", item["question"])
        print("Your answer:", item["your_answer"])
        print("Correct answer:", item["correct_answer"])
        print("Explanation:", item["explanation"])
