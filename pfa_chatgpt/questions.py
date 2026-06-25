import os
import pandas as pd
import ast
from pfa_models import Question

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(BASE_DIR, "questions.xlsx")

def parse_list_str(val, default=None):
    if pd.isna(val) or val == "N/A" or val == "['N/A']" or val == '["N/A"]':
        return default
    try:
        s_val = str(val).strip()
        if s_val.startswith("[") and s_val.endswith("]"):
            l = ast.literal_eval(s_val)
            if isinstance(l, list) and len(l) > 0:
                return str(l[0])
        return s_val
    except:
        return str(val) if not pd.isna(val) else default

def load_questions():
    if not os.path.exists(EXCEL_PATH):
        print(f"Warning: {EXCEL_PATH} not found.")
        return []

    df = pd.read_excel(EXCEL_PATH)
    questions = []

    ans_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    # Map L1-L5 to 1-5
    diff_map = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5}

    for _, row in df.iterrows():
        ans_letter = str(row["Answer"]).strip().upper()
        correct_idx = ans_map.get(ans_letter, 0)

        diff_str = str(row["Difficulty Level"]).strip().upper()
        difficulty = diff_map.get(diff_str, 3)

        q = Question(
            question_id=str(row["Index"]),
            text=str(row["Question"]),
            options=[
                str(row["Options A"]),
                str(row["Options B"]),
                str(row["Options C"]),
                str(row["Options D"]),
            ],
            correct_index=correct_idx,
            explanation=str(row.get("Explanation", "")),
            subject=parse_list_str(row.get("Subject"), "General Medicine"),
            organ_system=parse_list_str(row.get("Organ System")),
            disease_tag=parse_list_str(row.get("Disease Tags")),
            topic=parse_list_str(row.get("Topic")),
            competency=parse_list_str(row.get("NMC_Competency"), "General"),
            thinking_level="HoT" if str(row.get("Thinking Level", "")).upper() == "HOT" else "LoT",
            difficulty=difficulty,
        )
        questions.append(q)

    print(f"Loaded {len(questions)} questions from Excel.")
    return questions

QUESTIONS = load_questions()
