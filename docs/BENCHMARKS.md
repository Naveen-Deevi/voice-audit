# Empirical Benchmarks & Quality Report

All benchmarks were executed offline, CPU-only, using `make bench` (`scripts/run_benchmarks.py`) against committed code.

## Environment & Dataset Parameters

- **Hardware:** Apple M2 (8 CPU cores, `arm64`), 8 GB RAM
- **OS & Runtime:** macOS 27.2.1 (`macOS-27.2.1-arm64-arm-64bit`), Python `3.10.19`
- **Training Split (`dev`, Bank A):** `1,500` synthetic calls, `seed=101`
- **Held-Out Split (`heldout`, Bank B):** `2,000` synthetic calls, `seed=202` (disjoint paraphrase templates)
- **Adversarial Split:** `8` hand-authored challenging transcripts (`src/voice_audit/datagen/adversarial.py`)
- **Scale Benchmark Split:** `100,000` synthetic calls, `seed=404`, `batch_size=64`
- **Note on Synthetic Labels:** Reported precision/recall/ECE are measured on synthetic Bank B data and hand-authored adversarial cases; disjoint phrasing banks and hard negatives are used to guard against rule overfitting.

---

## 1. Per-Tier Single-Call Latency (2,000 Held-Out Calls)

| Pipeline Stage | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Tier 1 (Deterministic Rules) | 0.2242 | 0.2968 | 0.3372 | 0.2284 | All 10 rules + 4 state machines |
| Tier 2 (Calibrated ML, 1-call) | 1.6785 | 1.7726 | 1.9032 | 1.6896 | TF-IDF + LogisticRegression (3 soft rules) |
| Tier 3 (StubJudge) | 0.0050 | 0.0142 | 0.0163 | 0.0062 | Invoked on 143/2,000 calls (7.15%) |
| **End-to-End (Single Call)** | **1.9104** | **2.0591** | **2.2052** | **1.9235** | Full Tier 1 + Tier 2 + conditional Tier 3 |

---

## 2. 100,000-Call Scale Throughput (`seed=404`, Vectorized Batch=64)

### Durable SQLite WAL + Leased Workers (`SqliteWorkQueue`)

| Workers | Enqueue (s) | Drain (s) | Total (s) | Drain Throughput | End-to-End Throughput | Audit p50 / p95 / p99 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.892 | 77.915 | 78.807 | 1,283.4 calls/s | 1,268.9 calls/s | 0.2204 / 0.2862 / 0.3395 |
| 4 | 0.899 | 74.523 | 75.423 | **1,341.9 calls/s** | **1,325.9 calls/s** | 0.2212 / 0.2860 / 0.3247 |
| 8 | 0.884 | 76.186 | 77.070 | 1,312.6 calls/s | 1,297.5 calls/s | 0.2213 / 0.2877 / 0.3312 |

### In-Memory Bounded Queue (`InMemoryWorkQueue`, No Disk Persistence)

| Workers | Enqueue (s) | Drain (s) | Total (s) | Drain Throughput | End-to-End Throughput |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.126 | 43.798 | 43.924 | **2,283.2 calls/s** | **2,276.6 calls/s** |
| 4 | 0.153 | 45.923 | 46.076 | 2,177.5 calls/s | 2,170.3 calls/s |
| 8 | 0.094 | 46.439 | 46.533 | 2,153.4 calls/s | 2,149.0 calls/s |

**Scaling Analysis:** Single-host throughput (~1,342 calls/sec durable; ~2,283 calls/sec in-memory) exceeds the 100k/day target (~1.2 calls/sec avg, ~12 calls/sec at 10x peak) by **>100x**. Beyond 4 threads on SQLite (or 1 thread in-memory), throughput plateaus due to SQLite's single-writer WAL transaction lock (`BEGIN IMMEDIATE`) and the CPython GIL during Pydantic/regex execution.

---

## 3. Out-of-Sample Quality on Disjoint Held-Out Bank B (`N=2,000`)

| Rule | Precision | Recall | F1 | TP | FP | FN | TN | Flagged Rate (95% Wilson CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| R01 | 1.0000 | 1.0000 | 1.0000 | 75 | 0 | 0 | 1925 | 3.75% [3.00%, 4.68%] |
| R02 | 1.0000 | 1.0000 | 1.0000 | 158 | 0 | 0 | 1842 | 7.90% [6.80%, 9.16%] |
| R03 | 1.0000 | 1.0000 | 1.0000 | 65 | 0 | 0 | 1935 | 3.25% [2.56%, 4.12%] |
| R04 | 1.0000 | 1.0000 | 1.0000 | 79 | 0 | 0 | 1921 | 3.95% [3.18%, 4.90%] |
| R05 | 1.0000 | 1.0000 | 1.0000 | 68 | 0 | 0 | 1932 | 3.40% [2.69%, 4.29%] |
| R06 | 1.0000 | 1.0000 | 1.0000 | 70 | 0 | 0 | 1930 | 3.50% [2.78%, 4.40%] |
| R07 | 1.0000 | 1.0000 | 1.0000 | 80 | 0 | 0 | 1920 | 4.00% [3.23%, 4.95%] |
| R08 | 1.0000 | 1.0000 | 1.0000 | 89 | 0 | 0 | 1911 | 4.45% [3.63%, 5.44%] |
| R09 | 1.0000 | 1.0000 | 1.0000 | 81 | 0 | 0 | 1919 | 4.05% [3.27%, 5.01%] |
| R10 | 1.0000 | 1.0000 | 1.0000 | 70 | 0 | 0 | 1930 | 3.50% [2.78%, 4.40%] |

- **Adversarial Suite:** `8/8` exact multi-rule matches (negated OTP/guarantee, quoted opt-out, spoken Verhoeff Aadhaar + spaced Luhn card, Hinglish code-switching, split-across-turns DNC, sarcasm + benign 4-digit ref, 60-turn call, UTC-to-IST off-hours).

---

## 4. Tier-2 Calibration (Held-Out Bank B) & Statistical Sample Sizing

- **R05:** `ECE = 0.0203` (`[0.0, 0.2)`: count=1993, mean_pred=0.0129, emp=0.0306; `[0.2, 0.4)`: count=7, mean_pred=0.2626, emp=1.000)
- **R06:** `ECE = 0.0263` (`[0.0, 0.2)`: count=1999, mean_pred=0.0086, emp=0.0345; `[0.2, 0.4)`: count=1, mean_pred=0.2485, emp=1.000)
- **R09:** `ECE = 0.0326` (`[0.0, 0.2)`: count=2000, mean_pred=0.0079, emp=0.0405)

*Note:* Low ECE reflects low base rates (~3.5–4.0%) and Platt-scaled conservative probability shrinkage when Bank B uses unseen n-grams compared to Bank A; Tier-1 semantic patterns maintain recall while PSI/KS detects the distribution shift.

### Sample Size Needed for Secondary PASS-Set Audit (95% Confidence)

| Expected Miss Rate ($p$) | Margin of Error ($\pm E$) | Required Sample Size ($n$) |
| :---: | :---: | :---: |
| 1.0% | $\pm 0.5\%$ | 1,522 |
| 1.0% | $\pm 1.0\%$ | 381 |
| 2.0% | $\pm 0.5\%$ | 3,012 |
| 2.0% | $\pm 1.0\%$ | 753 |
| 5.0% | $\pm 0.5\%$ | 7,300 |
| 5.0% | $\pm 1.0\%$ | 1,825 |
