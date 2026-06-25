# Medical MCQ Validation Platform

An end-to-end medical multiple-choice question validation platform built with
FastAPI, AWS S3, Databricks, SearXNG, Europe PMC, Groq, and a browser-based
dashboard.

The system accepts teacher-authored Excel or CSV question banks, processes each
upload as an isolated batch, produces a clean Databricks Gold dataset, retrieves
trusted medical evidence, validates the marked answers, calculates confidence
and risk scores, and exports detailed reports for review.

## Key Features

- Upload `.xlsx`, `.xls`, or `.csv` teacher sheets from a dashboard.
- Convert Excel workbooks to CSV before storage.
- Store every upload under a unique S3 batch path.
- Trigger Databricks Jobs API 2.1 automatically.
- Use an S3 JSON parameter handoff for Databricks Free Edition.
- Produce batch-specific Gold output.
- Retrieve trusted medical evidence through SearXNG.
- Fall back to Europe PMC when trusted SearXNG evidence is unavailable.
- Validate MCQs with Groq using retrieved evidence only.
- Classify answers as `CORRECT`, `INCORRECT`, `MEDICAL_UNCERTAIN`, or
  `VALIDATION_FAILED`.
- Preserve system verdicts when optional human review is added.
- Calculate rule-based probability/risk and Bayesian posterior scores.
- Write CSV, JSON, JSONL, Markdown, and diagnostic reports.
- Prevent stale validation reports from appearing after a new upload.
- Include a separate multi-dimensional PFA adaptive quiz prototype.

## Architecture

```text
Teacher workbook
      |
      v
FastAPI dashboard
      |
      +--> Excel-to-CSV conversion
      |
      +--> S3 raw upload
      |      raw_uploads/demo_user/<batch_id>/<file>.csv
      |
      +--> S3 parameter handoff
      |      job_params/latest_params.json
      |
      +--> Databricks Jobs API 2.1
             |
             +--> Bronze table
             +--> Silver table
             +--> Gold table
             +--> Batch Gold CSV
                    gold/demo_user/<batch_id>/
                          |
                          v
                  Local batch validator
                          |
                          +--> SearXNG
                          +--> Europe PMC fallback
                          +--> Groq validation
                          |
                          v
                  Reports and dashboard
```

## Repository Layout

```text
mcq_project/
├── backend/
│   ├── app.py
│   └── mcq_api.py
├── data/
│   └── General Surgery-Qbank-nmc-tagged.xlsx
├── medmcqa_huggingface/
│   ├── build_index.py
│   ├── evaluate_retrieval.py
│   └── search_mcq.py
├── retrieval/
│   ├── build_index_excel.py
│   ├── random_quiz_excel.py
│   └── search_excel.py
├── validation_rag/
│   ├── demo_ui.py
│   ├── batch_validate.py
│   ├── validate_mcq.py
│   ├── search_reference.py
│   ├── ingest_mcqs.py
│   ├── cluster_mcqs.py
│   ├── test_probability_scoring.py
│   ├── batch_api/
│   ├── static/
│   │   └── index.html
│   ├── reference_index/
│   └── reports/
├── pfa_chatgpt/
│   ├── app.py
│   ├── pfa_calculator.py
│   ├── pfa_engine.py
│   ├── pfa_models.py
│   ├── pfa_store.py
│   ├── questions.py
│   ├── test_pfa.py
│   └── static/index.html
├── searxng/
│   ├── MCQ_INTEGRATION.md
│   ├── settings.mcq.example.yml
│   ├── searx/engines/mcq_qbank.py
│   └── mcq_search/
├── home.html
├── convert_excel_to_csv.py
├── upload_pipeline.py
├── test_s3.py
├── requirements.txt
└── .env.example
```

Generated indexes, reports, uploads, caches, local environments, and secret
files are intentionally excluded from Git.

## Main Components

### Dashboard Backend

`validation_rag/demo_ui.py` is the primary FastAPI application.

It:

- Serves the dashboard.
- Validates upload extensions.
- Sanitizes filenames.
- Converts Excel files to CSV with pandas.
- Generates a per-upload batch ID.
- Uploads CSV files to S3.
- Writes the Databricks parameter JSON.
- Triggers the Databricks Job.
- Tracks the current batch.
- Checks Databricks run status.
- Downloads only the current batch's Gold output.
- Starts validation.
- Serves results and CSV downloads.
- Supports interactive MCQ answer explanations.

Important endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serve the dashboard |
| `POST` | `/api/upload-to-s3` | Convert, upload, and trigger Databricks |
| `POST` | `/api/validate-current-sheet` | Validate the current Gold batch |
| `POST` | `/api/upload-and-validate` | Direct local upload and validation |
| `GET` | `/api/validation-report.csv` | Download the current report |
| `GET` | `/api/sample-mcq` | Load a sample question |
| `POST` | `/api/explain-answer` | Check and explain an answer |

### Dashboard Frontend

`validation_rag/static/index.html` is a dependency-free single-page dashboard.

It includes:

- Teacher sheet upload controls.
- S3 and Databricks status messages.
- Batch validation controls.
- Summary counters.
- Verdict filters.
- Evidence and reasoning display.
- Human final-review status.
- CSV download.
- Interactive sample-question mode.

The frontend currently sends one long-running request to
`POST /api/validate-current-sheet`. It does not yet poll incremental progress.

### Validation Pipeline

`validation_rag/batch_validate.py` orchestrates batch validation.

It supports:

- Concurrent validation.
- Optional similarity clustering.
- Optional packed Groq requests.
- Incremental JSONL checkpoints.
- Resume and cache modes.
- Token-usage summaries.
- Uncertain-result diagnostics.
- Human review merging.
- Rule-based probability scoring.
- Bayesian posterior scoring.

The finalized report keeps the original system verdict unchanged.

### Evidence Retrieval

`validation_rag/search_reference.py` builds focused search queries and retrieves
medical evidence.

Retrieval order:

1. Query SearXNG.
2. Filter results to trusted medical sources.
3. Rank results by medical-term and phrase overlap.
4. Retry trusted SearXNG engines such as PubMed.
5. Fall back to Europe PMC.
6. Assign `HIGH`, `MEDIUM`, or `LOW` retrieval quality.

### Groq Validation

`validation_rag/validate_mcq.py` validates one MCQ or a packed group.

The model receives:

- Question text.
- Options A-D.
- Retrieved trusted evidence.
- No answer key.

It returns:

```text
proposed_answer
supported
confidence
evidence
reasoning
evidence_quality
```

The application then compares the evidence-supported answer with the teacher's
marked answer.

Verdicts:

| Verdict | Meaning |
|---|---|
| `CORRECT` | Supported proposed answer matches the marked answer |
| `INCORRECT` | Supported proposed answer differs from the marked answer |
| `MEDICAL_UNCERTAIN` | Evidence, support, or parsing is insufficient |
| `VALIDATION_FAILED` | API or processing failure |

## Upload and S3 Flow

### Accepted files

- `.xlsx`
- `.xls`
- `.csv`

Excel files are read with pandas and converted to temporary CSV files.

### Batch ID

Every upload receives a unique identifier:

```text
YYYYMMDDTHHMMSSZ-<8-character UUID>
```

Example:

```text
20260624T105624Z-b5baa021
```

The current temporary user is:

```text
demo_user
```

### Raw upload path

```text
s3://medicalbacket/raw_uploads/demo_user/<batch_id>/<safe_filename>.csv
```

Uploads are never written directly to the shared `raw_uploads/` root.

## Databricks Integration

### Job trigger

The backend calls:

```text
POST {DATABRICKS_HOST}/api/2.1/jobs/run-now
```

Request body:

```json
{
  "job_id": "DATABRICKS_JOB_ID"
}
```

The token is supplied through the authorization header and is never logged.

### Parameter workaround

Databricks Free Edition exposed job parameters in run metadata but did not
reliably populate notebook widgets. The project therefore writes:

```text
s3://medicalbacket/job_params/latest_params.json
```

Example:

```json
{
  "input_path": "s3://medicalbacket/raw_uploads/demo_user/<batch_id>/questions.csv",
  "batch_id": "<batch_id>",
  "user_id": "demo_user"
}
```

The notebook reads this JSON in its first cell instead of using
`dbutils.widgets.get()`.

## Databricks ETL

The notebook performs the following steps:

1. Read `job_params/latest_params.json`.
2. Extract `input_path`, `batch_id`, and `user_id`.
3. Derive the current batch directory.
4. Run Auto Loader against only that batch.
5. Use batch-specific schema and checkpoint locations.
6. Write Bronze data to:

   ```text
   dataengineering.medicalmcq.bronze_mcq
   ```

7. Read the current uploaded CSV directly.
8. Remove rows missing required question or option values.
9. Write Silver data to:

   ```text
   dataengineering.medicalmcq.silver_mcq
   ```

10. Select normalized validation columns.
11. Write the Gold table:

    ```text
    dataengineering.medicalmcq.gold_mcqs_validation
    ```

12. Export Gold CSV files to:

    ```text
    s3://medicalbacket/gold/demo_user/<batch_id>/
    ```

13. Add `validation_batch_id` to the S3 Gold export.
14. Archive and remove the original raw input.

The dashboard validates the batch-specific S3 Gold export, not the shared
Databricks table.

## Batch Isolation

Current batch metadata is stored locally in:

```text
validation_rag/reports/current_batch.json
```

Example:

```json
{
  "batch_id": "20260624T105624Z-b5baa021",
  "user_id": "demo_user",
  "input_path": "s3://medicalbacket/raw_uploads/demo_user/.../questions.csv",
  "databricks_run_id": 39758556635895,
  "validated": false
}
```

Isolation safeguards:

- Every upload receives a new `batch_id`.
- Old report files are immediately replaced with an empty current-batch report.
- `results.json` is accepted only when its `batch_id` matches the current batch.
- Gold data is downloaded only from `gold/demo_user/<batch_id>/`.
- Downloaded rows receive `validation_batch_id`.
- A zero-row Gold batch returns `No valid MCQs found`.
- Old results are not displayed for new uploads.

## Validation Report Lifecycle

When validation starts:

1. `results.json`, `results.csv`, and `results.jsonl` are cleared for the batch.
2. Rows are appended incrementally to `results.jsonl`.
3. Final `results.json` and `results.csv` are written after the full batch
   completes.
4. The final JSON report is stamped with the current `batch_id`.

This explains why the dashboard may show `Loading validation report...` while
the JSONL checkpoint is still growing.

## Human Review

An optional file can be placed at:

```text
validation_rag/reports/human_review.csv
```

Required columns:

```csv
question_id,human_verdict
```

Added report fields:

```text
human_verdict
human_reviewed
final_review_status
```

Special handling:

```text
system verdict = MEDICAL_UNCERTAIN
human verdict  = CORRECT
final status   = RETRIEVAL_MISS_CONFIRMED_CORRECT
```

The system `verdict` field is never changed.

## Probability and Risk Scoring

### Existing rule-based scoring

The original scoring remains unchanged:

```text
probability_score
probability_score_percent
risk_score
risk_score_percent
risk_score_label
```

It combines finalized verdict, confidence, support, evidence quality, retrieval
quality, disagreement, and error signals.

### Bayesian posterior scoring

Additional fields:

```text
prior_correct_probability
evidence_likelihood
posterior_correct_probability
posterior_correct_probability_percent
posterior_risk_percent
posterior_risk_label
```

Default prior:

```text
P(correct) = 0.75
```

It can be changed with:

```dotenv
BAYESIAN_PRIOR_CORRECT=0.75
```

Posterior calculation:

```python
prior_odds = prior / (1 - prior)
evidence_odds = evidence_likelihood / (1 - evidence_likelihood)
posterior_odds = prior_odds * evidence_odds
posterior = posterior_odds / (1 + posterior_odds)
```

Evidence likelihoods:

| Finalized result | Strong evidence | Other evidence |
|---|---:|---:|
| `CORRECT` | `0.95` | `0.85` |
| `INCORRECT` | `0.10` | `0.20` |
| `MEDICAL_UNCERTAIN` | `0.50` | `0.50` |
| Failed/rate-limited | `0.50` | `0.50` |

Uncertain and failed posterior values are clamped to `0.40-0.60`.

Risk labels:

| Posterior risk | Label |
|---:|---|
| `< 30%` | Low risk |
| `30% to < 60%` | Moderate risk |
| `>= 60%` | High risk |

## Reports

Reports are generated under:

```text
validation_rag/reports/
```

| File | Purpose |
|---|---|
| `current_batch.json` | Active upload metadata |
| `results.jsonl` | Incremental checkpoint |
| `results.json` | Final structured report |
| `results.csv` | Spreadsheet-compatible report |
| `summary.md` | Human-readable summary |
| `uncertain_diagnostics.json` | Retrieval diagnostics |
| `uncertain_diagnostics.csv` | Diagnostic spreadsheet |
| `human_review.csv` | Optional human review input |
| `clusters.json` | Similarity cluster output |

Generated reports are ignored by Git.

## PFA Adaptive Quiz Prototype

`pfa_chatgpt/` contains a separate Flask prototype implementing
multi-dimensional Performance Factor Analysis.

Tracked dimensions include:

- Subject
- Competency
- Topic
- Thinking level
- Organ system
- Disease tag
- General performance

It supports time decay, difficulty weighting, weighted successes/failures,
mastery normalization, prediction, attempt updates, and student profiles.

Run it with:

```bash
cd pfa_chatgpt
python -m pip install -r requirements.txt
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## SearXNG Integration

The repository contains only project-specific SearXNG integration files, not a
vendored SearXNG checkout or virtual environment.

Relevant files:

```text
searxng/searx/engines/mcq_qbank.py
searxng/settings.mcq.example.yml
searxng/MCQ_INTEGRATION.md
```

The custom engine expects a local MCQ search service at:

```text
http://127.0.0.1:5001/search
```

Never commit a real SearXNG `secret_key`. Supply it through
`SEARXNG_SECRET`.

## Environment Variables

Copy the template:

```bash
cp .env.example .env
```

Then configure:

```dotenv
# Groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile

# Bayesian scoring
BAYESIAN_PRIOR_CORRECT=0.75

# AWS
AWS_ACCESS_KEY_ID=your_aws_access_key_id
AWS_SECRET_ACCESS_KEY=your_aws_secret_access_key
AWS_REGION=us-east-1
S3_BUCKET=medicalbacket
S3_UPLOAD_PREFIX=raw_uploads/

# Databricks
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
DATABRICKS_TOKEN=your_databricks_token
DATABRICKS_JOB_ID=your_databricks_job_id

# Retrieval
SEARXNG_URL=http://127.0.0.1:8888
SEARXNG_TIMEOUT=5
SEARXNG_RAW_PAGES=3
EUROPE_PMC_TIMEOUT=8

# PFA Flask application
FLASK_SECRET_KEY=replace_with_a_random_secret
```

Never commit `.env`, `.env.*`, credentials, or tokens.

## Installation

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/amitojsingh1306-prog/mcq_project.git
cd mcq_project

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

## Running the Dashboard

```bash
python -m uvicorn validation_rag.demo_ui:app \
  --host 127.0.0.1 \
  --port 8010
```

Or:

```bash
python validation_rag/demo_ui.py
```

Open:

```text
http://127.0.0.1:8010
http://127.0.0.1:8010/docs
```

If the port is already occupied, choose another:

```bash
python -m uvicorn validation_rag.demo_ui:app \
  --host 127.0.0.1 \
  --port 8012
```

## Running Batch Validation

Validate the full workbook:

```bash
python -m validation_rag.batch_validate \
  "data/General Surgery-Qbank-nmc-tagged.xlsx"
```

Validate a small sample:

```bash
python -m validation_rag.batch_validate \
  "data/General Surgery-Qbank-nmc-tagged.xlsx" \
  --limit 10
```

Useful options:

```text
--concurrency 5|10|20
--resume
--use-cache
--use-clustering
--packed-mode
--pack-size 10
--evidence-k 3
```

## Tests

Validation scoring:

```bash
python -m unittest validation_rag.test_probability_scoring
```

PFA:

```bash
python -m pytest pfa_chatgpt/test_pfa.py -q
```

Compile checks:

```bash
python -m py_compile \
  validation_rag/demo_ui.py \
  validation_rag/batch_validate.py \
  validation_rag/search_reference.py \
  validation_rag/validate_mcq.py
```

## Git Branches

Development is separated by module:

| Branch | Scope |
|---|---|
| `chore/git-cleanup` | Generated-file cleanup and ignore rules |
| `feature/backend` | Backend API changes |
| `feature/validation-rag` | Validation pipeline and dashboard |
| `feature/pfa-chatgpt` | PFA adaptive quiz prototype |
| `feature/frontend` | Root landing page |
| `feature/tools-config` | Dependencies, environment template, utilities |
| `feature/searxng` | Project-specific SearXNG integration |
| `feature/docs` | Repository documentation |

Feature branches are pushed independently and are not merged into `main`
without explicit approval.

## Known Limitations

- Dashboard validation is synchronous and does not expose incremental progress.
- `latest_params.json` is shared and can be overwritten by simultaneous uploads.
- `user_id` is currently hardcoded to `demo_user`.
- Local final report filenames are shared across users.
- Bronze, Silver, and Gold Databricks tables are shared.
- The Databricks notebook contains duplicate Bronze streaming writes.
- Authentication and authorization are not implemented.
- Validation runs are not managed by a persistent background job queue.
- The PFA prototype uses an in-memory store.
- The dashboard table does not display Bayesian columns; they are available in
  exported reports.
- Temporary report-state logging is enabled for diagnostics.

## Security and Repository Hygiene

The following must never be committed:

```text
.env
.env.*
*.env
__pycache__/
.DS_Store
generated indexes
cache files
logs
uploads/
generated reports
local virtual environments
```

Before committing:

```bash
git status
git diff --cached --name-only
```

Check that no secret file or generated artifact is staged.

## Current End-to-End Flow

```text
1. Teacher uploads Excel/CSV.
2. Backend validates and sanitizes the file.
3. Excel is converted to CSV.
4. A unique batch_id is generated.
5. CSV is uploaded to batch-specific S3 raw storage.
6. latest_params.json is written to S3.
7. Databricks Job is triggered.
8. Databricks processes only the current batch.
9. Gold data is written to the shared table and batch-specific S3 folder.
10. Dashboard checks the Databricks run.
11. Current Gold CSV is downloaded locally.
12. Each MCQ retrieves trusted medical evidence.
13. Groq proposes the evidence-supported answer.
14. System verdict and risk scores are finalized.
15. Optional human review is merged without changing the system verdict.
16. Reports are written and shown in the dashboard.
```

## License

No project-specific license has been added yet. Add an appropriate license
before public production distribution.
