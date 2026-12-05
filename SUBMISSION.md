Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Deevi Venkata Sai Naveen
Institution & Roll Identifier: VIT-AP University, 23BCE7982
GitHub Repository Link: https://github.com/Naveen-Deevi/voice-audit
Target Commit Hash: ef077480f54a52e6298009d988ae27f5f8856a99 (final code commit)

## 1. Problem Definition
Autonomous AI voice agents across collections, KYC, loan reminders, and support (~100k calls/day; ~1.2 calls/sec avg, ~12 calls/sec peak) risk compliance and borrower harms (missing disclosures, pre-verification leaks, PII/OTP exposure, ignored opt-outs, misrepresentation, harassment, off-hours dialing). With modest throughput, the core challenge is **provable auditing reliability**: zero silent drops, exactly-once verdicts across crashes, deterministic replay, and statistical miss-rate/drift bounds. Rules R01–R10 draw on TRAI DND and RBI fair-practices themes (verify exact text before citing).

## 2. Solution Approach with Usecase
Operators load `configs/policy.yaml` (`make run`/`make serve`), ingest transcripts (`POST /calls`, `/calls/batch`, JSONL), and inspect verdicts in the UI. Calls enter a bounded `WorkQueue`, are claimed via leases by `WorkerPool`, flow through three tiers (rules → calibrated ML → conditional judge), and commit atomically to SQLite WAL.
**Trade-offs:** (a) Deterministic Tier-1 rules enforce critical invariants (`R01`–`R04`) while ML + optional LLM handle nuance—avoiding pure-LLM cost and non-determinism. (b) SHA-256 `call_id` hashing drives `PASS` sampling for replay determinism. (c) `ack_batch` eliminates per-call WAL commits.

## 3. User Interface Design
FastAPI serves a single-page dashboard (`GET /`) polling `/health`, `/metrics`, `/violations`, and `/review-queue`. It displays: (1) KPIs (`Ingested`, `PASS`, `FLAGGED`, `Human Review`, `Quarantined`) and `p50`/`p95` latency; (2) **Conservation Invariant** badge; (3) PSI/KS **Drift Monitor** banner; (4) per-rule rates with 95% Wilson CIs; (5) Human Review & Quarantine queue; and (6) filterable Violation Feed highlighting `evidence_span` quotes and turn indices.

## 4. System Architecture & Technical Approach
- **Domain & Policy (`domain/`, `policy/`):** Pydantic v2 schemas enforce strict types and tz-aware timestamps; `PolicyConfig` computes a canonical SHA-256 hash.
- **Normalization & Tier-1 (`normalize/`, `rules/`):** Idempotent NFKC, Hinglish canonicalization, spoken-digit extraction, Luhn/Verhoeff/PAN validators, clause negation guards, and turn state machines (`R02`, `R04`, `R08`, `R09`).
- **Tier-2 ML (`ml/`):** Vectorized TF-IDF + Platt-calibrated `LogisticRegression` trained deterministically (`seed=42`) on Bank A `dev` for soft rules (`R05`, `R06`, `R09`).
- **Tier-3 Judge (`judge/`):** Abstract `Judge` with offline `StubJudge` (default) and optional `OllamaJudge` (strict JSON, retries, timeout fallback to `NEEDS_HUMAN_REVIEW`). Invoked only in `[0.35, 0.70)` ambiguity or sampled `PASS` calls; never overrides Tier-1 critical violations.
- **Storage & Monitoring (`store/`, `ingest/`, `monitoring/`):** `WorkQueue` abstracts `SqliteWorkQueue` (WAL, `BEGIN IMMEDIATE` leases) and `InMemoryWorkQueue`. `monitoring/stats.py` computes Wilson CIs, sample sizes, ECE, PSI, and KS drift alerts.

## 5. Invariants, Concurrency & Edge Conditions
Verified in `tests/test_invariants.py`:
1. **Exactly-once (`test_invariant_1_exactly_once`):** `call_id` primary keys + `ON CONFLICT DO NOTHING` deduplicate concurrent submissions and retries.
2. **Conservation (`test_invariant_2_conservation_no_silent_drops`):** Malformed, oversized, non-UTF8, and empty payloads quarantine (`ingested == passed + flagged + needs_review + quarantined`).
3. **Determinism (`test_invariant_3_determinism_replay`):** Identical verdicts across runs and worker counts (`1`, `4`, `8`).
4. **Crash-resume (`test_invariant_4_crash_resume_equivalence`):** Expired leases from killed workers reclaim cleanly, matching clean runs.
5. **Critical recall floor (`test_invariant_5_critical_rule_recall_floor`):** Critical rules (`R01`–`R04`) achieve ≥ 0.95 recall on Bank B held-out calls.
6. **LLM-failure safety (`test_invariant_6_llm_failure_safety`):** Timeouts, bad JSON, or rogue downgrades never drop calls or remove critical violations.
7. **Policy versioning (`test_invariant_7_policy_versioning`):** Verdicts persist `policy_version` immutably.
Additional tests cover Hypothesis idempotency, filler/ASR-perturbation monotonicity, `429 Retry-After` backpressure, and adversarial/independent cases.

## 6. Empirical Benchmarks & Performance Metrics
Measured offline on Apple M2 (8 cores, 8 GB RAM, macOS, Python 3.10.19):
- **Single-Call Latency (N=2,000):** Tier-1 `p50=0.224 ms`, Tier-2 `p50=1.679 ms`, E2E `p50=1.910 ms` / `p95=2.059 ms`.
- **100k-Call Throughput (`seed=404`, batch=64):** SQLite WAL: `1,283.4` (1w), **`1,341.9`** (4w), `1,312.6` (8w) calls/sec (`75.4s` at 4w). In-Memory: `2,283.2` (1w) calls/sec.
- **Quality (Optimistic Synthetic vs Independent):** Synthetic Bank B (`N=2,000`) scored `1.000` P/R (`8/8` adversarial; ECE `0.020–0.033`), which is optimistic because one author/generator built both banks. On an **independently authored 40-case set**, unmodified recall was **`0.769`** (`35/40`, `P=1.000`); after fixing the `R02` verification-denial guard, **`R=0.808`** (`36/40`, `P=1.000`, `F1=0.894`). `make run` finishes in `~3.4s`.

## 7. Trade-Off Analysis & Scalability Limits
Durable SQLite throughput (~1,342 calls/sec) already exceeds 10x peak (~12 calls/sec) by >100x. At higher peaks or heavy LLM usage, real bottlenecks are SQLite single-writer lock contention, single-node failure domain, Tier-3 LLM HTTP latency/cost, and human-review queue SLA. **Remediation:** Swap `SqliteWorkQueue` for Kafka/SQS, persist to Postgres (`SKIP LOCKED`, `ON CONFLICT DO NOTHING`), scale stateless workers horizontally, and batch Tier-3 LLM calls on GPU vLLM workers.

## 8. AI Assistance Audit Log
Built with Antigravity (Gemini); all behavior, tests, and benchmarks were locally verified. **Real bugs diagnosed:** (1) `R03` flagged protective OTP advisories on Bank B (`precision=0.529`) due to broad `please...otp` matching; fixed via clause splitting and explicit request verbs. (2) Per-call SQLite commits stalled 100k runs (>120s); fixed via `ack_batch`. (3) Independent eval exposed `R02` marking `"not my date of birth"` as verified; fixed with denial guard.
