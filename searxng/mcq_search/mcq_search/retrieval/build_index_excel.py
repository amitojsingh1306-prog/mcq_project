import pandas as pd
import os
import shutil
from whoosh.index import create_in
from whoosh.fields import Schema, TEXT, ID

EXCEL_FILE = "/Users/amitoj/Library/Containers/net.whatsapp.WhatsApp/Data/tmp/documents/110625F9-DA52-47F7-9C6D-AE803295F00B/General Surgery-Qbank-nmc-tagged.xlsx"

if os.path.exists("excel_index"):
    shutil.rmtree("excel_index")

os.makedirs("excel_index", exist_ok=True)

df = pd.read_excel(EXCEL_FILE)

print("Rows:", len(df))
print("Columns:", list(df.columns))

schema = Schema(
    mcq_id=ID(stored=True),
    question=TEXT(stored=True),
    option_a=TEXT(stored=True),
    option_b=TEXT(stored=True),
    option_c=TEXT(stored=True),
    option_d=TEXT(stored=True),
    answer=TEXT(stored=True),
    explanation=TEXT(stored=True),
    content=TEXT(stored=True)
)

ix = create_in("excel_index", schema)
writer = ix.writer()

for i, row in df.iterrows():

    question = str(row.get("Question", ""))

    option_a = str(row.get("Option A", ""))
    option_b = str(row.get("Option B", ""))
    option_c = str(row.get("Option C", ""))
    option_d = str(row.get("Option D", ""))

    answer = str(row.get("Answer", ""))
    explanation = str(row.get("Explanation", ""))

    content = " ".join([
        question,
        option_a,
        option_b,
        option_c,
        option_d,
        explanation
    ])

    writer.add_document(
        mcq_id=str(i),
        question=question,
        option_a=option_a,
        option_b=option_b,
        option_c=option_c,
        option_d=option_d,
        answer=answer,
        explanation=explanation,
        content=content
    )

writer.commit()

print("Excel index built successfully")
