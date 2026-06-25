from __future__ import annotations

from pathlib import Path


REPORT_PATH = Path(__file__).resolve().parent / "reports" / "throughput_analysis.md"


def main() -> None:
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
