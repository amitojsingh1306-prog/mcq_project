# MCQ SearXNG Integration

This directory contains the project-specific SearXNG integration only.
The full SearXNG checkout and its local virtual environment are not vendored.

Copy `searx/engines/mcq_qbank.py` into a SearXNG installation and apply the
settings from `settings.mcq.example.yml` to the instance's local settings.

The engine expects the MCQ search API at `http://127.0.0.1:5001/search`.
Do not commit a production `secret_key`; provide it through `SEARXNG_SECRET`.
