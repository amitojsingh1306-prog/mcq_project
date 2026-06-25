from __future__ import annotations

import argparse
from pathlib import Path

from whoosh import index
from whoosh.fields import ID, TEXT, Schema

try:
    from .ingest_mcqs import ingest_mcqs
except ImportError:  # Allows: python validation_rag/build_reference_index.py
    from ingest_mcqs import ingest_mcqs


PACKAGE_DIR = Path(__file__).resolve().parent
INDEX_DIR = PACKAGE_DIR / "reference_index"


def mcq_to_reference_text(mcq: dict) -> str:
    """Convert an MCQ row into retrievable reference text without explanations."""
    options = mcq.get("options", {})
    return "\n".join(
        [
            f"Question: {mcq.get('question', '')}",
            f"A. {options.get('A', '')}",
            f"B. {options.get('B', '')}",
            f"C. {options.get('C', '')}",
            f"D. {options.get('D', '')}",
            f"Marked answer: {mcq.get('marked_answer') or 'UNKNOWN'}",
        ]
    )


def build_reference_index(
    mcq_file: str | Path,
    index_dir: str | Path = INDEX_DIR,
) -> int:
    """Build a Whoosh index from the MCQ input file, excluding explanations."""
    mcq_path = Path(mcq_file)
    index_path = Path(index_dir)
    schema = Schema(
        source=ID(stored=True),
        chunk_id=ID(stored=True),
        text=TEXT(stored=True),
    )

    index_path.mkdir(parents=True, exist_ok=True)
    for path in index_path.glob("*"):
        if path.name != ".gitkeep" and path.is_file():
            path.unlink()

    ix = index.create_in(index_path, schema)
    writer = ix.writer()
    chunk_count = 0

    for mcq in ingest_mcqs(mcq_path):
        writer.add_document(
            source=mcq_path.name,
            chunk_id=str(mcq.get("mcq_id")),
            text=mcq_to_reference_text(mcq),
        )
        chunk_count += 1

    writer.commit()
    return chunk_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an MCQ reference Whoosh index.")
    parser.add_argument("mcq_file", help="Path to the MCQ xlsx/csv/json file.")
    parser.add_argument("--index-dir", default=str(INDEX_DIR))
    args = parser.parse_args()

    count = build_reference_index(args.mcq_file, args.index_dir)
    print(f"Indexed {count} MCQ reference rows.")


if __name__ == "__main__":
    main()
