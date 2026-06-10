from datasets import load_dataset
from whoosh.index import create_in
from whoosh.fields import Schema, TEXT, ID, NUMERIC
from whoosh.analysis import StemmingAnalyzer
import os
import shutil

dataset = load_dataset("openlifescienceai/medmcqa")
train = dataset["train"]

if os.path.exists("indexdir"):
    shutil.rmtree("indexdir")

os.makedirs("indexdir", exist_ok=True)

analyzer = StemmingAnalyzer()

schema = Schema(
    mcq_id=ID(stored=True),
    question=TEXT(stored=True, analyzer=analyzer),
    opa=TEXT(stored=True, analyzer=analyzer),
    opb=TEXT(stored=True, analyzer=analyzer),
    opc=TEXT(stored=True, analyzer=analyzer),
    opd=TEXT(stored=True, analyzer=analyzer),
    cop=NUMERIC(stored=True),
    exp=TEXT(stored=True, analyzer=analyzer),
    content=TEXT(stored=True, analyzer=analyzer)
)

ix = create_in("indexdir", schema)
writer = ix.writer()

for i, row in enumerate(train):
    content = " ".join([
        str(row["question"]),
        str(row["opa"]),
        str(row["opb"]),
        str(row["opc"]),
        str(row["opd"]),
        str(row["subject_name"]),
        str(row["topic_name"]),
        str(row["exp"])
    ])

    writer.add_document(
        mcq_id=str(i),
        question=str(row["question"]),
        opa=str(row["opa"]),
        opb=str(row["opb"]),
        opc=str(row["opc"]),
        opd=str(row["opd"]),
        cop=int(row["cop"]),
        exp=str(row["exp"]),
        content=content
    )

writer.commit()
print("Index rebuilt successfully with explanations")
