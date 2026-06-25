from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

try:
    from .ingest_mcqs import ingest_mcqs
except ImportError:  # Allows: python validation_rag/cluster_mcqs.py
    from ingest_mcqs import ingest_mcqs


PACKAGE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = PACKAGE_DIR / "reports"


def mcq_cluster_text(mcq: dict[str, Any]) -> str:
    """Build clustering text from question and options only."""
    options = mcq.get("options", {})
    return " ".join(
        [
            str(mcq.get("question", "")),
            str(options.get("A", "")),
            str(options.get("B", "")),
            str(options.get("C", "")),
            str(options.get("D", "")),
        ]
    ).strip()


def cluster_mcqs(
    mcqs: list[dict[str, Any]],
    threshold: float = 0.90,
    max_cluster_size: int = 20,
) -> list[dict[str, Any]]:
    """Cluster near-duplicate MCQs using TF-IDF cosine similarity."""
    if not mcqs:
        return []

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("cluster threshold must be between 0.0 and 1.0")
    if max_cluster_size < 1:
        raise ValueError("max cluster size must be at least 1")

    texts = [mcq_cluster_text(mcq) for mcq in mcqs]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)

    radius = max(0.0, 1.0 - threshold)
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute")
    neighbors.fit(matrix)

    assigned: set[int] = set()
    clusters: list[dict[str, Any]] = []

    for index, mcq in enumerate(mcqs):
        if index in assigned:
            continue

        distances, indices = neighbors.radius_neighbors(matrix[index], radius=radius)
        candidates = sorted(
            (
                (int(candidate_index), float(1.0 - distance))
                for candidate_index, distance in zip(indices[0], distances[0])
                if int(candidate_index) not in assigned
            ),
            key=lambda item: (-item[1], item[0]),
        )

        selected = candidates[:max_cluster_size]
        if not selected:
            selected = [(index, 1.0)]

        member_indices = [candidate_index for candidate_index, _ in selected]
        for member_index in member_indices:
            assigned.add(member_index)

        cluster_id = f"C{len(clusters) + 1:06d}"
        similarities = {
            str(mcqs[member_index].get("mcq_id")): round(similarity, 6)
            for member_index, similarity in selected
        }
        clusters.append(
            {
                "cluster_id": cluster_id,
                "representative_mcq_id": str(mcq.get("mcq_id")),
                "member_mcq_ids": [
                    str(mcqs[member_index].get("mcq_id")) for member_index in member_indices
                ],
                "representative_question": mcq.get("question", ""),
                "size": len(member_indices),
                "similarities": similarities,
            }
        )

    return clusters


def save_clusters(clusters: list[dict[str, Any]], path: str | Path | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = Path(path) if path else REPORTS_DIR / "clusters.json"
    output_path.write_text(json.dumps(clusters, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster similar MCQs with TF-IDF cosine similarity.")
    parser.add_argument("mcq_file", help="Path to an MCQ xlsx/csv/json file.")
    parser.add_argument("--limit", type=int, default=None, help="Cluster only the first N MCQs.")
    parser.add_argument("--cluster-threshold", type=float, default=0.90)
    parser.add_argument("--max-cluster-size", type=int, default=20)
    args = parser.parse_args()

    mcqs = ingest_mcqs(args.mcq_file)
    if args.limit is not None:
        mcqs = mcqs[: args.limit]

    clusters = cluster_mcqs(mcqs, args.cluster_threshold, args.max_cluster_size)
    output_path = save_clusters(clusters)
    print(f"Saved {len(clusters)} clusters to {output_path}")


if __name__ == "__main__":
    main()
