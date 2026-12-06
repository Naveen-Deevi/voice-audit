# Yubi Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

- **Candidate Name:** Deevi Venkata Sai Naveen
- **Institution & Roll:** VIT-AP University, `23BCE7982`
- **GitHub Repo:** https://github.com/Naveen-Deevi/voice-audit
- **Target Commit Hash:** `49bac3ef3cb77a3b05104f00a7177bd080244d39` (final code commit; docs-only commit follows)

---

## Overview

`voice-audit` is a deterministic, durable compliance auditing platform for autonomous AI voice agents operating across collections, KYC, loan-reminder, and customer support calls. It evaluates transcripts against a versioned YAML policy ([configs/policy.yaml](configs/policy.yaml)) across three tiers (deterministic rules + state machines, calibrated ML classifier, and optional LLM judge), enforces exactly-once leased processing over SQLite WAL, and exposes live operational metrics, Wilson confidence intervals, and PSI/KS drift alerts via FastAPI and a single-page dashboard.

> **Regulatory Note:** Policy rules `R01`–`R10` are inspired by general telecom and lending compliance themes (TRAI DND / unsolicited commercial communication principles and RBI fair-practices / recovery conduct themes). Verify exact regulatory text before citing formally; no specific clause numbers are asserted here.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    A["Call Intake (POST /calls, /calls/batch, JSONL)"] --> B["Bounded WorkQueue (SqliteWorkQueue / InMemory)"]
    B -->|Leased batch claim| C["WorkerPool (1..N threads)"]
    C --> D{"Schema & Size Gate"}
    D -->|Malformed / Oversized| Q["ERROR_QUARANTINED"]
    D -->|Valid CallTranscript| T1["Tier 1: Deterministic Rules & State Machines (R01-R10)"]
    T1 --> T2["Tier 2: Calibrated TF-IDF + LogisticRegression (R05, R06, R09)"]
    T2 -->|Ambiguity band OR deterministic PASS sample| T3["Tier 3: Judge (StubJudge offline / OllamaJudge optional)"]
    T2 -->|Clear PASS or High-Confidence Flag| V["Idempotent Verdict Upsert (SQLite WAL)"]
    T3 -->|Safe Fallback on Error; Never Downgrades Tier-1| V
    Q --> V
    V --> M["FastAPI (/metrics, /violations, /verdicts) & Dashboard UI (/)"]
```

---

## One-Command Offline Run (< 3 Minutes, Zero API Keys, Zero GPU)

### Local (`make run`)

```bash
make run
```

This single command:
1. Loads the versioned policy ([configs/policy.yaml](configs/policy.yaml)).
2. Deterministically trains the Tier-2 calibrated classifier on synthetic Bank A `dev` data (`seed=101`).
3. Ingests the committed 2,000-call [sample dataset](data/sample/sample_calls.jsonl), plus 8 adversarial transcripts and 6 malformed poison payloads into a fresh SQLite WAL database (`artifacts/sample_audit.db`).
4. Drains all queued work via a 4-worker leased pool, evaluates out-of-sample generalization on disjoint Bank B `heldout` data (`seed=202`), verifies conservation and adversarial invariants, and prints the summary table.

### Docker (`docker build` & `docker run`)

```bash
docker build -t yubi-voice-audit:latest .
docker run --rm yubi-voice-audit:latest
```

To run the unit, invariant, property-based, and API tests inside the container:

```bash
docker run --rm yubi-voice-audit:latest pytest
```

---

## Developer Commands

| Command | Purpose |
| :--- | :--- |
| `make run` | End-to-end offline pipeline execution on committed sample data (~3s) |
| `make serve` | Run E2E ingestion and keep FastAPI + Dashboard live at `http://localhost:8000` |
| `make test` | Run full `pytest` suite with coverage report (unit, invariant, Hypothesis, API) |
| `make bench` | Run 100k-call scale, per-tier latency, held-out quality, and ECE benchmarks |
| `make lint` | Run `ruff check` and strict `mypy` type checking |
| `make clean` | Remove local SQLite DBs, model artifacts, and caches |

### Batch CLI (`python -m voice_audit.cli`)

Audit any JSONL file (accepting both raw `CallTranscript` lines and labeled `{"transcript": {...}}` lines; malformed lines are quarantined cleanly):

```bash
python -m voice_audit.cli audit --input data/sample/sample_calls.jsonl --output artifacts/verdicts.jsonl --policy configs/policy.yaml --workers 4
```

---

## API Endpoints & Dashboard

- `GET /` — Single-page compliance dashboard (KPI counters, conservation badge, drift banner, per-rule Wilson 95% CIs, human-review/quarantine queue, filterable violation feed with evidence spans).
- `POST /calls` — Ingest single call (returns `202`, or `429` with `Retry-After: 2` under queue saturation).
- `POST /calls/batch` — Batch ingestion of call payloads.
- `GET /verdicts/{call_id}` — Fetch deterministic terminal `AuditVerdict`.
- `GET /violations?rule=&severity=&since=` — Filter persisted violations.
- `GET /metrics` — Live counts, conservation status, latency percentiles, Wilson 95% CIs, and PSI/KS drift alerts.
- `GET /health` & `GET /policy` — Service health and active versioned policy config.

---

## Configuration & Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VOICE_AUDIT_POLICY` | `configs/policy.yaml` | Path to versioned policy YAML |
| `VOICE_AUDIT_DB` | `artifacts/voice_audit.db` | SQLite WAL database path |
| `VOICE_AUDIT_MODEL` | `artifacts/tier2_model.pkl` | Saved Tier-2 classifier artifact path |
| `VOICE_AUDIT_WORKERS` | `4` | Background worker threads |
| `VOICE_AUDIT_MAX_QUEUE` | `10000` | Bounded queue capacity before `429` backpressure |
| `VOICE_AUDIT_JUDGE` | `stub` | `stub` (default offline) or `ollama` (local Ollama HTTP endpoint) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint when `VOICE_AUDIT_JUDGE=ollama` |
| `OLLAMA_MODEL` | `llama3.1:8b` | Ollama model tag |

---

## Assumptions & Synthetic Data Honesty

1. **Synthetic Evaluation Labels:** No proprietary Yubi call transcripts were provided; `dev` (Bank A, `seed=101`), `heldout` (Bank B, `seed=202`), `sample` (`seed=303`), and `scale` (`seed=404`) datasets are generated locally with **disjoint phrasing templates** between Bank A and Bank B, plus hand-authored adversarial cases to prevent overfitting.
2. **Deterministic Audit Sampling:** Secondary review sampling of `PASS` calls uses SHA-256 hashing of `call_id` rather than stateful RNG so replay determinism holds regardless of worker count or execution order.
3. **Single-Host Durability:** SQLite WAL provides ACID durability and lease recovery on a single host up to >2,500 calls/sec; horizontal scale-out swaps `SqliteWorkQueue` for Kafka/SQS + Postgres behind the `WorkQueue` interface.
