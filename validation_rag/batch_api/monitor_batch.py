from __future__ import annotations

import argparse
import time
from collections import Counter
from typing import Any

try:
    from .common import JOBS_PATH, load_groq_client, object_to_dict, read_json, write_json
except ImportError:  # Allows: python validation_rag/batch_api/monitor_batch.py
    from common import JOBS_PATH, load_groq_client, object_to_dict, read_json, write_json


PENDING_STATUSES = {"validating"}
RUNNING_STATUSES = {"in_progress", "finalizing"}
COMPLETED_STATUSES = {"completed"}
FAILED_STATUSES = {"failed", "expired", "cancelled", "cancelling"}


def _status_bucket(status: str | None) -> str:
    if status in PENDING_STATUSES:
        return "pending"
    if status in RUNNING_STATUSES:
        return "running"
    if status in COMPLETED_STATUSES:
        return "completed"
    if status in FAILED_STATUSES:
        return "failed"
    return "pending"


def refresh_statuses() -> dict[str, Any]:
    payload = read_json(JOBS_PATH, None)
    if not payload:
        raise FileNotFoundError(f"No jobs file found at {JOBS_PATH}. Run submit_batch.py first.")

    client = load_groq_client()
    counts: Counter[str] = Counter()

    for job in payload.get("jobs", []):
        batch_id = job.get("batch_id")
        if not batch_id:
            job["status"] = "missing_batch_id"
            counts["failed"] += 1
            continue

        batch = object_to_dict(client.batches.retrieve(batch_id))
        status = batch.get("status")
        job["status"] = status
        job["output_file_id"] = batch.get("output_file_id")
        job["error_file_id"] = batch.get("error_file_id")
        job["request_counts"] = batch.get("request_counts")
        job["batch"] = batch
        counts[_status_bucket(status)] += 1

    payload["last_checked_at"] = int(time.time())
    write_json(JOBS_PATH, payload)
    return {
        "pending": counts["pending"],
        "running": counts["running"],
        "completed": counts["completed"],
        "failed": counts["failed"],
        "jobs": payload.get("jobs", []),
    }


def print_status(summary: dict[str, Any]) -> None:
    print(f"pending: {summary['pending']}")
    print(f"running: {summary['running']}")
    print(f"completed: {summary['completed']}")
    print(f"failed: {summary['failed']}")
    for job in summary["jobs"]:
        request_counts = job.get("request_counts") or {}
        print(
            f"{job.get('batch_id')} | {job.get('status')} | "
            f"requests={request_counts} | output={job.get('output_file_id')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor Groq batch job statuses.")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()

    while True:
        summary = refresh_statuses()
        print_status(summary)
        if not args.watch:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
