# AI Assistance Audit Notes

This log records real mistakes, failing tests, bugs, and corrections encountered during development so Section 8 of `SUBMISSION.md` contains verifiable, factual entries.

## Entries

1. **R03 False Positives on Protective OTP Advisories (Milestone 3)**
   - **What happened:** On the held-out evaluation split (`seed=202`, Bank B), `test_tier1_generalizes_to_disjoint_heldout_bank_b` failed with R03 precision dropping to `0.529`.
   - **Diagnosis:** `OTP_PIN_REQUEST_RE` matched `\\bplease\\b.{0,20}\\botp\\b` without requiring a request verb, and `OTP_PIN_NEGATION_RE` assumed the negation word (`never`) always preceded `otp`, so protective advisories like `"Please keep your OTP and PIN private; automated agents will never ask for them."` triggered a false positive.
   - **Fix:** Removed the overly broad `please ... otp` match, required an explicit credential-request verb (`share/tell/dictate/provide/enter/...`), split turns into clauses before checking negation, and added protective-advisory negation (`keep ... private`). Re-ran tests and held-out R03 precision/recall passed >= 0.95.

2. **R04 State Machine Fired After Opt-Out Was Already Honored (Milestone 3)**
   - **What happened:** On held-out Bank B, R04 precision was `0.677` because compliant calls where the agent honored opt-out in turn `t+1` and delivered a closing summary in turn `t+2` triggered `"failed to conclude within 1 turn"`.
   - **Diagnosis:** The R04 state machine did not track an `opt_out_honored` state transition once the agent acknowledged DNC, so any subsequent closing summary turn exceeded `k=1` unless it repeated DNC phrasing.
   - **Fix:** Added explicit `opt_out_honored` state transition so post-acknowledgment closing turns do not trigger a timeout violation, while still flagging any renewed sales pitch (`is_pitch and not is_honor`).

3. **Hinglish Recording Disclosure Missed by R01 Regex (Milestone 4/5)**
   - **What happened:** `test_invariant_6_llm_failure_safety` and `test_ollama_judge_success_and_malformed_fallback` failed because the selected compliant call opened with `"Namaste, main Yubi ki automated AI assistant hoon aur yeh call quality ke liye record ho rahi hai."` and got flagged as `R01`.
   - **Diagnosis:** `normalize_text` converted `"ho rahi hai"` to `"is being"`, leaving `"record is being"`, while `RECORDING_DISCLOSURE_RE` only matched `recorded` or `recording` (and matching bare `record` would false-match `"checking the record"`).
   - **Fix:** Extended `RECORDING_DISCLOSURE_RE` with `record\\s+(?:is\\s+being|ho\\s+rahi|ki\\s+ja)` so Hinglish passive recording disclosures match without matching noun uses like `"the record"`.

4. **SQLite Per-Row Commit Bottleneck Under 100k Scale Benchmark (Milestone 7)**
   - **What happened:** The first 100,000-call benchmark stalled over 120 seconds on the SQLite `workers=1` pass.
   - **Diagnosis:** `WorkerPool._process_one_batch` claimed 64 items in one transaction and vectorized Tier-2 ML across the batch, but then called `queue.ack(verdict)` 64 separate times in a loop—issuing 100,000 individual `BEGIN IMMEDIATE ... COMMIT` WAL transactions instead of batching the commit.
   - **Fix:** Added `ack_batch` to `WorkQueue` and `complete_work_batch` to `SQLiteStore` so all verdicts and work-item updates for a claimed batch commit atomically in a single WAL transaction.
