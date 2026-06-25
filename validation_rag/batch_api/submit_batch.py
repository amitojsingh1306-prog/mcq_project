from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

try:
    from .common import (
        JOBS_PATH,
        MANIFEST_PATH,
        ensure_import_path,
        load_groq_client,
        object_to_dict,
        read_json,
        write_json,
    )
except ImportError:  # Allows: python validation_rag/batch_api/submit_batch.py
    from common import (
        JOBS_PATH,
        MANIFEST_PATH,
        ensure_import_path,
        load_groq_client,
        object_to_dict,
        read_json,
        write_json,
    )

ensure_import_path()

from validation_rag.batch_validate import batch_validate


def _is_batch_plan_403(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 403:
        return True

    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 403:
        return True

    message = str(exc).lower()
    return "403" in message and ("not available for your plan" in message or "forbidden" in message)


def _batch_unavailable_payload(
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    exc: Exception,
) -> dict[str, Any]:
    return {
        "manifest_path": str(manifest_path),
        "submitted_at": int(time.time()),
        "batch_api_available": False,
        "fallback": "online_validation",
        "error": f"{type(exc).__name__}: {exc}",
        "jobs": [
            {
                "input_path": item.get("path"),
                "request_count": item.get("request_count", 0),
                "file_id": item.get("file_id"),
                "batch_id": item.get("batch_id"),
                "creation_time": int(time.time()),
                "status": "batch_api_unavailable_for_plan",
            }
            for item in manifest.get("files", [])
        ],
    }


def _run_online_fallback(
    manifest: dict[str, Any],
    *,
    fallback_limit: int | None,
    fallback_concurrency: int,
    fallback_use_clustering: bool,
) -> dict[str, Any]:
    input_file = manifest.get("input_file")
    if not input_file:
        raise ValueError("Manifest does not include input_file, so online fallback cannot run.")

    print("Switching to online validation mode.")
    print("Online mode writes incrementally to validation_rag/reports/results.jsonl and supports resume.")
    return batch_validate(
        input_file,
        limit=fallback_limit,
        use_clustering=fallback_use_clustering,
        concurrency=fallback_concurrency,
        resume=True,
        benchmark=True,
    )


def submit_batches(
    *,
    manifest_path: Path = MANIFEST_PATH,
    completion_window: str = "24h",
    fallback_online: bool = True,
    fallback_limit: int | None = None,
    fallback_concurrency: int = 10,
    fallback_use_clustering: bool = False,
) -> dict[str, Any]:
    manifest = read_json(manifest_path, None)
    if not manifest:
        raise FileNotFoundError(f"No manifest found at {manifest_path}. Run build_batch_jsonl.py first.")

    client = load_groq_client()
    jobs: list[dict[str, Any]] = []

    for item in manifest.get("files", []):
        path = Path(item["path"])
        if not path.exists():
            raise FileNotFoundError(f"Batch input file not found: {path}")

        try:
            with path.open("rb") as fh:
                uploaded = object_to_dict(client.files.create(file=fh, purpose="batch"))

            batch = object_to_dict(
                client.batches.create(
                    completion_window=completion_window,
                    endpoint=manifest.get("endpoint", "/v1/chat/completions"),
                    input_file_id=uploaded["id"],
                )
            )
        except Exception as exc:
            if not _is_batch_plan_403(exc):
                raise

            print("Groq Batch API is not available for this account or plan (403).")
            print("Keeping the generated batch files for future use, but not submitting them.")
            payload = _batch_unavailable_payload(
                manifest_path=manifest_path,
                manifest=manifest,
                exc=exc,
            )
            write_json(JOBS_PATH, payload)
            write_json(manifest_path, manifest)
            if fallback_online:
                payload["online_fallback_summary"] = _run_online_fallback(
                    manifest,
                    fallback_limit=fallback_limit,
                    fallback_concurrency=fallback_concurrency,
                    fallback_use_clustering=fallback_use_clustering,
                )
                write_json(JOBS_PATH, payload)
            else:
                print("Online fallback was disabled with --no-fallback-online.")
            return payload

        job = {
            "input_path": str(path),
            "request_count": item.get("request_count", 0),
            "file_id": uploaded.get("id"),
            "batch_id": batch.get("id"),
            "creation_time": int(time.time()),
            "status": batch.get("status"),
            "output_file_id": batch.get("output_file_id"),
            "error_file_id": batch.get("error_file_id"),
            "batch": batch,
        }
        jobs.append(job)
        item["file_id"] = job["file_id"]
        item["batch_id"] = job["batch_id"]
        item["status"] = job["status"]
        print(f"submitted {path.name}: file_id={job['file_id']} batch_id={job['batch_id']} status={job['status']}")

    payload = {
        "manifest_path": str(manifest_path),
        "submitted_at": int(time.time()),
        "completion_window": completion_window,
        "jobs": jobs,
    }
    write_json(JOBS_PATH, payload)
    write_json(manifest_path, manifest)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Groq batch JSONL files and create batch jobs.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument("--no-fallback-online", action="store_true")
    parser.add_argument("--fallback-limit", type=int, default=None)
    parser.add_argument("--fallback-concurrency", type=int, default=10, choices=[5, 10, 20])
    parser.add_argument("--fallback-use-clustering", action="store_true")
    args = parser.parse_args()

    payload = submit_batches(
        manifest_path=args.manifest,
        completion_window=args.completion_window,
        fallback_online=not args.no_fallback_online,
        fallback_limit=args.fallback_limit,
        fallback_concurrency=args.fallback_concurrency,
        fallback_use_clustering=args.fallback_use_clustering,
    )
    if payload.get("batch_api_available") is False:
        print("Batch API unavailable; fallback handling completed.")
        print(f"Jobs file: {JOBS_PATH}")
        return

    print(f"Groq jobs submitted: {len(payload['jobs'])}")
    print(f"Jobs file: {JOBS_PATH}")


if __name__ == "__main__":
    main()
