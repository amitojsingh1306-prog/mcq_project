# Medsy PFA Quiz — Flask Prototype

Multi-Dimensional Weighted Performance Factor Analysis quiz system.

## Project layout

```
pfa_quiz/
├── app.py              # Flask routes (API + static serving)
├── pfa_models.py       # Data classes: PFAScore, Question, PFAConfig, Attempt
├── pfa_calculator.py   # Pure math: sigmoid, time decay, discount, update
├── pfa_engine.py       # High-level: predict_probability, update_after_attempt
├── pfa_store.py        # In-memory store (swap for PostgreSQL in production)
├── questions.py        # Hard-coded question bank
├── test_pfa.py         # pytest unit + integration tests
├── requirements.txt
└── static/
    └── index.html      # Single-page quiz UI
```

## Quickstart

```bash
pip install -r requirements.txt
python app.py            # http://localhost:5000
```

## Run tests

```bash
python -m pytest test_pfa.py -v
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Quiz UI |
| GET | `/api/questions` | Shuffled question list (no answers) |
| POST | `/api/predict` | P(correct) for a question |
| POST | `/api/attempt` | Record answer, update PFA scores |
| GET | `/api/profile` | All dimension scores for the session student |
| GET | `/api/reset` | Wipe session scores |

### POST /api/predict
```json
{ "question_id": "q1" }
```
Response:
```json
{
  "probability": 0.21,
  "dimension_scores": { "subject": 0.0, "competency": 0.0, ... },
  "logit": -1.3
}
```

### POST /api/attempt
```json
{ "question_id": "q1", "chosen_index": 0 }
```
Response:
```json
{
  "correct": true,
  "correct_index": 0,
  "explanation": "...",
  "new_probability": 0.22,
  "dimensions_updated": 6
}
```

## PFA algorithm summary

```
P(correct) = sigmoid(β₀ + Σ γ_dim × mastery_dim + γ_diff × difficulty)

mastery_dim = β_s × WS_decayed + β_f × WF_decayed

WS / WF updated incrementally:
  decay existing scores to now
  weight = difficulty_weight × discount_factor (1/√n_dims)
  add weight to WS (correct) or WF (incorrect)
```

Default parameters (`PFAConfig`):

| Parameter | Default | Meaning |
|-----------|---------|---------|
| β₀ | -0.5 | Baseline difficulty intercept |
| β_s | 0.10 | Success weight |
| β_f | -0.15 | Failure weight |
| γ_subject | 0.30 | Subject dimension weight |
| γ_competency | 0.25 | Competency dimension weight |
| time_decay_rate | 0.95 | 5% knowledge loss per day |

## Production upgrade path

1. Replace `InMemoryPFAStore` with a PostgreSQL-backed class using the `pfa_scores` schema from the implementation guide.
2. Move `PFAConfig` into the `pfa_config` DB table for hot-reloading.
3. Add JWT authentication; replace `session["student_id"]` with a real user ID.
4. Wire `pfa_attempts` table for full audit trail and offline recomputation.
