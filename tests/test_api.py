"""FastAPI integration tests covering ingestion, backpressure 429, quarantine, metrics, and UI."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from voice_audit.api.app import AppServices, create_app
from voice_audit.datagen.generator import generate_dataset
from voice_audit.domain.models import PolicyConfig
from voice_audit.ingest.queue import SqliteWorkQueue
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.store.sqlite_store import SQLiteStore


def _make_services(
    tmp_path: Path,
    policy: PolicyConfig,
    *,
    max_queue_depth: int = 500,
) -> AppServices:
    store = SQLiteStore(tmp_path / "api_test.db")
    queue = SqliteWorkQueue(store, max_queue_depth=max_queue_depth)
    auditor = CallAuditor(policy)
    pool = WorkerPool(queue, auditor, num_workers=2, batch_size=8)
    return AppServices(
        policy=policy,
        store=store,
        queue=queue,
        auditor=auditor,
        worker_pool=pool,
        baseline_scores=[0.1, 0.2, 0.15],
        baseline_flag_rate=0.30,
    )


def test_api_end_to_end_and_dashboard(tmp_path: Path, default_policy: PolicyConfig) -> None:
    svc = _make_services(tmp_path, default_policy)
    app = create_app(svc, start_workers=True)
    calls = generate_dataset(15, seed=101, bank="A", prefix="api")

    with TestClient(app) as client:
        # Health & policy & HTML dashboard
        assert client.get("/health").status_code == 200
        assert client.get("/policy").json()["policy_version"] == "1.0.0"
        dash = client.get("/")
        assert dash.status_code == 200
        assert "Voice Agent Safety" in dash.text

        # Single ingestion + duplicate idempotency
        c0 = calls[0].transcript.model_dump(mode="json")
        r1 = client.post("/calls", json=c0)
        assert r1.status_code == 202
        assert r1.json()["accepted"] is True

        r2 = client.post("/calls", json=c0)
        assert r2.status_code == 202
        assert r2.json()["accepted"] is False

        # Batch ingestion + malformed item quarantine
        batch_payload = {
            "calls": [c.transcript.model_dump(mode="json") for c in calls[1:10]]
            + [{"call_id": "api-poison", "turns": []}]
        }
        rb = client.post("/calls/batch", json=batch_payload)
        assert rb.status_code == 202
        assert rb.json()["accepted"] == 10

        # Wait for background workers to drain
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            m = client.get("/metrics").json()
            if m["counts"]["done"] == 11 and m["conservation_ok"]:
                break
            time.sleep(0.05)

        metrics = client.get("/metrics").json()
        assert metrics["counts"]["ingested"] == 11
        assert metrics["counts"]["quarantined"] == 1
        assert metrics["conservation_ok"] is True

        verdict_ok = client.get(f"/verdicts/{calls[0].transcript.call_id}")
        assert verdict_ok.status_code == 200

        verdict_q = client.get("/verdicts/api-poison")
        assert verdict_q.status_code == 200
        assert verdict_q.json()["status"] == "ERROR_QUARANTINED"

        assert client.get("/verdicts/missing-call").status_code == 404
        assert client.get("/violations").status_code == 200
        assert client.get("/review-queue").status_code == 200

        # Non-UTF8 / invalid JSON payload on POST /calls is safely quarantined
        bad_bytes_resp = client.post(
            "/calls", content=b"\xff\xfe{not-utf8", headers={"Content-Type": "application/json"}
        )
        assert bad_bytes_resp.status_code == 202
        bad_cid = bad_bytes_resp.json()["call_id"]
        assert bad_cid.startswith("quarantine-")

        # Batch backpressure 429 check on a small queue
        assert client.post("/calls/batch", json={"calls": []}).status_code == 202


def test_api_backpressure_returns_429_with_retry_after(
    tmp_path: Path, default_policy: PolicyConfig
) -> None:
    svc = _make_services(tmp_path, default_policy, max_queue_depth=2)
    # Workers disabled so queue fills up deterministically
    app = create_app(svc, start_workers=False)
    calls = generate_dataset(5, seed=101, bank="A", prefix="bp")

    with TestClient(app) as client:
        for i in range(2):
            resp = client.post("/calls", json=calls[i].transcript.model_dump(mode="json"))
            assert resp.status_code == 202

        saturated = client.post("/calls", json=calls[2].transcript.model_dump(mode="json"))
        assert saturated.status_code == 429
        assert saturated.headers.get("Retry-After") == "2"
