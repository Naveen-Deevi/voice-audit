Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Deevi Venkata Sai Naveen
Institution & Roll Identifier: VIT-AP University, 23BCE7982
GitHub Repository Link: https://github.com/Naveen-Deevi/voice-audit
Target Commit Hash: 76ecbefd709684cb79c761c699c5c7a1463227a6 (final code commit; docs-only commit follows)

## 1. Problem Definition
Autonomous AI voice agents across collections, KYC, loan reminders, and support (~100k calls/day; ~1.2/sec avg, ~12/sec 10x peak) risk compliance and borrower harms (omitted disclosures, pre-verification leaks, PII/OTP exposure, ignored opt-outs, misrepresentation, harassment, off-hours calls). With modest throughput, the hard challenge is **provable auditing reliability**: zero silent drops, exactly-once verdicts across crashes, deterministic replay, and statistical miss-rate/drift bounds. Rules R01–R10 draw on TRAI DND and RBI fair-practices themes (verify exact text before citing).

## 2. Solution Approach with Usecase
Operators load `configs/policy.yaml` (`make run`/`make serve`), ingest transcripts (`POST /calls`, `/calls/batch`, JSONL), and inspect verdicts in the UI. Calls enter a bounded `WorkQueue`, are claimed via leases by `WorkerPool`, pass through three tiers (rules → calibrated ML → conditional judge), and commit atomically to SQLite WAL.
**Trade-offs:** (a) Deterministic Tier-1 rules guard critical invariants (`R01`–`R04`) while ML + optional LLM handle nuance—avoiding pure-LLM cost and non-determinism. (b) SHA-256 `call_id` hashing drives `PASS` sampling for replay determinism. (c) `ack_batch` removes per-call WAL commits.

## 3. User Interface Design
FastAPI serves a single-page dashboard (`GET /`) polling `/health`, `/metrics`, `/violations`, and `/review-queue`. It displays: (1) KPIs (`Ingested`, `PASS`, `FLAGGED`, `Human Review`, `Quarantined`) and `p50`/`p95` latency; (2) **Conservation** badge; (3) PSI/KS **Drift** banner; (4) per-rule rates with 95% Wilson CIs; (5) Human Review & Quarantine queue; and (6) filterable Violation Feed with `evidence_span` quotes.

## 4. System Architecture & Technical Approach
- **Domain & Policy (`domain/`, `policy/`):** Pydantic v2 schemas enforce strict types and tz-aware timestamps; `PolicyConfig` computes canonical SHA-256 hashes.
- **Normalization & Tier-1 (`normalize/`, `rules/`):** Idempotent NFKC, Hinglish normalization, spoken-digit extraction, Luhn/Verhoeff/PAN checks, clause negation guards, and turn state machines (`R02`, `R04`, `R08`, `R09`).
- **Tier-2 ML (`ml/`):** Vectorized TF-IDF + Platt-calibrated `LogisticRegression` (`seed=42`) on Bank A `dev` for soft rules (`R05`, `R06`, `R09`).
- **Tier-3 Judge (`judge/`):** `Judge` ABC with offline `StubJudge` (default) and optional `OllamaJudge` (strict JSON, retries, timeout fallback to `NEEDS_HUMAN_REVIEW`). Invoked only in `[0.35, 0.70)` ambiguity or sampled `PASS` calls; never overrides Tier-1 critical violations.
- **Storage & Monitoring (`store/`, `ingest/`, `monitoring/`):** `WorkQueue` abstracts `SqliteWorkQueue` (WAL, `BEGIN IMMEDIATE` leases) and `InMemoryWorkQueue`. `monitoring/stats.py` computes Wilson CIs, sample sizes, ECE, PSI, and KS alerts.

## 5. Invariants, Concurrency & Edge Conditions
Verified in `tests/test_invariants.py`:
1. **Exactly-once (`test_invariant_1_exactly_once`):** `call_id` PK + `ON CONFLICT DO NOTHING` deduplicate concurrent submissions/retries.
2. **Conservation (`test_invariant_2_conservation_no_silent_drops`):** Malformed, oversized, non-UTF8, empty payloads quarantine (`ingested == passed + flagged + needs_review + quarantined`).
3. **Determinism (`test_invariant_3_determinism_replay`):** Identical verdicts across runs and worker counts (`1`, `4`, `8`).
4. **Crash-resume (`test_invariant_4_crash_resume_equivalence`):** Expired leases from killed workers reclaim cleanly, matching clean runs.
5. **Critical recall floor (`test_invariant_5_critical_rule_recall_floor`):** Critical rules (`R01`–`R04`) achieve ≥ 0.95 recall on Bank B held-out.
6. **LLM-failure safety (`test_invariant_6_llm_failure_safety`):** Timeouts, bad JSON, or rogue downgrades never drop calls or remove critical violations.
7. **Policy versioning (`test_invariant_7_policy_versioning`):** Verdicts persist `policy_version` immutably.
Additional tests cover Hypothesis idempotency, filler/ASR perturbations, `429 Retry-After` backpressure, and adversarial/independent sets.

## 6. Empirical Benchmarks & Performance Metrics
Offline benchmarks on Apple M2 (`8` cores, `8 GB` RAM, macOS `27.2.1`, `Python 3.10.19`; container/CI run `Python 3.11.11`, `Docker 29.10.1`):
- **Latency (`run_benchmarks.py`, `N=2,000` Bank B):** Tier-1 `p50=0.224 ms`, Tier-2 `p50=1.679 ms`, E2E `p50=1.910 ms` / `p95=2.059 ms`.
- **100k Throughput (`run_benchmarks.py`, `seed=404`, batch=64):** SQLite WAL: `1,283.4` (1w), **`1,341.9`** (4w), `1,312.6` (8w) calls/sec (`75.4s` at 4w). In-Memory: `2,283.2` (1w) calls/sec.
- **Quality:** Synthetic Bank B scored `1.000` P/R (`N=2,000` in `run_benchmarks.py`; `N=800` in `run_e2e.py`; `8/8` adversarial; ECE `0.020–0.033`), optimistic from single-author generation. On the **independent set** (`40` rule + `3` structural records, `43` lines), **unmodified baseline** recall was **`0.769`** (`35/40`, `P=1.000`, `F1=0.870`). After the `R02` denial-guard fix (same set, not held-out), `R=0.808` (`36/40`); misses (`ind-21`, `ind-26`, `ind-30`, `ind-36`) are known limitations.

## 7. Trade-Off Analysis & Scalability Limits
Durable SQLite (~1,342 calls/sec) exceeds 10x peak (~12 calls/sec) by >100x. At higher peaks or heavy LLM usage, bottlenecks are SQLite write contention, single-node failure domain, LLM HTTP latency/cost, and human-review SLA. **Remediation:** Swap `SqliteWorkQueue` for Kafka/SQS, use Postgres (`SKIP LOCKED`, `ON CONFLICT DO NOTHING`), scale stateless workers horizontally, and batch Tier-3 LLM calls on GPU vLLM workers.

## 8. AI Assistance Audit Log
**Tools:** Antigravity (Gemini) for code, refactoring, and test/benchmark runs; Claude (Anthropic) for problem selection, build prompt, review checklist, and draft independent test cases. **Real bugs diagnosed:** (1) `R03` flagged protective OTP advisories on Bank B (`P=0.529`); fixed via clause splitting and request verbs. (2) Per-call SQLite commits stalled 100k runs (>120s); fixed via `ack_batch`. (3) Independent eval exposed `R02` marking `"not my date of birth"` verified; fixed with denial guard. (4) CI `ubuntu-latest` resolved to Ubuntu 26.04 lacking Python 3.11.11; pinned `ubuntu-24.04`.
