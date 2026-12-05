"""FastAPI service exposing ingestion, audit verdict, violation, metrics, and UI endpoints."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from voice_audit import AUDITOR_VERSION
from voice_audit.domain.models import (
    AuditStatus,
    AuditVerdict,
    PolicyConfig,
    QueueFullError,
    Violation,
)
from voice_audit.ingest.queue import SqliteWorkQueue, WorkQueue
from voice_audit.judge.base import Judge
from voice_audit.judge.ollama import OllamaJudge
from voice_audit.judge.stub import StubJudge
from voice_audit.logging_config import configure_logging
from voice_audit.ml.classifier import Tier2Classifier
from voice_audit.monitoring.stats import (
    evaluate_drift,
    required_sample_size_for_miss_rate,
    wilson_confidence_interval,
)
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.policy.loader import load_policy
from voice_audit.store.sqlite_store import SQLiteStore

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@dataclass
class AppServices:
    """Dependency-injected runtime services attached to FastAPI app.state."""

    policy: PolicyConfig
    store: SQLiteStore
    queue: WorkQueue
    auditor: CallAuditor
    worker_pool: WorkerPool
    baseline_scores: list[float]
    baseline_flag_rate: float


class BatchIngestRequest(BaseModel):
    """Batch ingestion envelope accepting raw call dictionaries."""

    calls: list[dict[str, Any]] = Field(default_factory=list)


def _extract_call_id(raw_item: Any, raw_bytes: bytes) -> str:
    if isinstance(raw_item, dict):
        cid = raw_item.get("call_id")
        if isinstance(cid, str) and cid.strip():
            return cid.strip()
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    return f"quarantine-{digest}"


def _build_default_services() -> AppServices:
    policy_path = os.getenv("VOICE_AUDIT_POLICY", "configs/policy.yaml")
    db_path = os.getenv("VOICE_AUDIT_DB", "artifacts/voice_audit.db")
    model_path = os.getenv("VOICE_AUDIT_MODEL", "artifacts/tier2_model.pkl")
    num_workers = int(os.getenv("VOICE_AUDIT_WORKERS", "4"))
    max_queue_depth = int(os.getenv("VOICE_AUDIT_MAX_QUEUE", "10000"))

    policy = load_policy(policy_path)
    store = SQLiteStore(db_path)
    queue = SqliteWorkQueue(store, max_queue_depth=max_queue_depth)

    classifier: Tier2Classifier | None = None
    if Path(model_path).exists():
        classifier = Tier2Classifier.load(model_path)

    judge_mode = os.getenv("VOICE_AUDIT_JUDGE", "stub").lower()
    judge: Judge = (
        OllamaJudge(policy)
        if judge_mode == "ollama"
        else StubJudge(
            ambiguity_low=policy.defaults.ambiguity_low,
            ambiguity_high=policy.defaults.ambiguity_high,
        )
    )

    auditor = CallAuditor(policy, classifier=classifier, judge=judge)
    worker_pool = WorkerPool(queue, auditor, num_workers=num_workers)
    return AppServices(
        policy=policy,
        store=store,
        queue=queue,
        auditor=auditor,
        worker_pool=worker_pool,
        baseline_scores=[0.05, 0.08, 0.12, 0.15, 0.22, 0.09, 0.11, 0.18],
        baseline_flag_rate=0.32,
    )


def create_app(
    services: AppServices | None = None,
    *,
    start_workers: bool = True,
) -> FastAPI:
    """Create a FastAPI application with injected dependencies."""
    logger = configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services if services is not None else _build_default_services()
        app.state.services = svc
        if start_workers:
            svc.worker_pool.start_background()
            logger.info(
                "Worker pool started",
                extra={"extra_fields": {"workers": svc.worker_pool.num_workers}},
            )
        try:
            yield
        finally:
            if start_workers:
                svc.worker_pool.stop()
            svc.store.close()

    app = FastAPI(
        title="Yubi AI Voice Agent Safety & Invariant Auditor",
        version=AUDITOR_VERSION,
        lifespan=lifespan,
    )

    def get_services(request: Request) -> AppServices:
        svc: AppServices = request.app.state.services
        return svc

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        if not STATIC_INDEX_PATH.exists():
            return HTMLResponse("<h1>Dashboard unavailable</h1>", status_code=404)
        return HTMLResponse(STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.post("/calls", status_code=202)
    async def ingest_call(request: Request) -> Response:
        svc = get_services(request)
        raw_bytes = await request.body()
        if not raw_bytes:
            call_id = _extract_call_id(None, b"empty")
            payload_json = "{}"
        else:
            try:
                raw_text = raw_bytes.decode("utf-8")
                parsed = json.loads(raw_text)
                call_id = _extract_call_id(parsed, raw_bytes)
                payload_json = raw_text
            except (UnicodeDecodeError, json.JSONDecodeError):
                call_id = _extract_call_id(None, raw_bytes)
                payload_json = json.dumps({"corrupt_utf8_or_json": True, "call_id": call_id})

        try:
            accepted = svc.queue.enqueue(call_id, payload_json)
        except QueueFullError as exc:
            return JSONResponse(
                status_code=429,
                content={"detail": str(exc)},
                headers={"Retry-After": "2"},
            )
        return JSONResponse(
            status_code=202,
            content={
                "call_id": call_id,
                "accepted": accepted,
                "status": "queued" if accepted else "duplicate",
            },
        )

    @app.post("/calls/batch", status_code=202)
    def ingest_batch(body: BatchIngestRequest, request: Request) -> Response:
        svc = get_services(request)
        items: list[tuple[str, str]] = []
        for idx, raw_item in enumerate(body.calls):
            encoded = json.dumps(raw_item, separators=(",", ":")).encode("utf-8")
            cid = _extract_call_id(raw_item, encoded + str(idx).encode("utf-8"))
            items.append((cid, encoded.decode("utf-8")))

        try:
            accepted, skipped = svc.queue.enqueue_batch(items)
        except QueueFullError as exc:
            return JSONResponse(
                status_code=429,
                content={"detail": str(exc)},
                headers={"Retry-After": "2"},
            )
        return JSONResponse(
            status_code=202,
            content={
                "accepted": accepted,
                "skipped": skipped,
                "total": len(items),
            },
        )

    @app.get("/verdicts/{call_id}", response_model=AuditVerdict)
    def get_verdict(call_id: str, request: Request) -> AuditVerdict:
        svc = get_services(request)
        verdict = svc.store.get_verdict(call_id)
        if verdict is None:
            raise HTTPException(status_code=404, detail=f"Verdict not found for {call_id}")
        return verdict

    @app.get("/violations", response_model=list[Violation])
    def list_violations(
        request: Request,
        rule: str | None = Query(default=None),
        severity: str | None = Query(default=None),
        since: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> list[Violation]:
        svc = get_services(request)
        return svc.store.list_violations(
            rule_id=rule,
            severity=severity,
            since=since,
            limit=limit,
        )

    @app.get("/review-queue", response_model=list[AuditVerdict])
    def list_review_queue(
        request: Request,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[AuditVerdict]:
        svc = get_services(request)
        needs_review = svc.store.list_verdicts(status=AuditStatus.NEEDS_HUMAN_REVIEW, limit=limit)
        quarantined = svc.store.list_verdicts(status=AuditStatus.ERROR_QUARANTINED, limit=limit)
        combined = [*needs_review, *quarantined]
        combined.sort(key=lambda v: v.processed_at, reverse=True)
        return combined[:limit]

    @app.get("/metrics")
    def get_metrics(request: Request) -> dict[str, Any]:
        svc = get_services(request)
        counts = svc.store.get_counts()
        total_v = counts["total_verdicts"]
        conservation_ok = (
            counts["done"] == total_v
            and (
                counts["passed"]
                + counts["flagged"]
                + counts["needs_review"]
                + counts["quarantined"]
            )
            == total_v
        )

        latencies = svc.store.get_all_latencies_ms()
        if latencies:
            arr = np.asarray(latencies, dtype=float)
            lat_stats = {
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "mean_ms": round(float(np.mean(arr)), 4),
            }
        else:
            lat_stats = {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}

        rule_counts = svc.store.get_rule_violation_counts()
        per_rule: list[dict[str, Any]] = []
        for rule in svc.policy.rules:
            cnt = rule_counts.get(rule.id, 0)
            rate, lo, hi = wilson_confidence_interval(cnt, total_v)
            per_rule.append(
                {
                    "rule_id": rule.id,
                    "name": rule.name,
                    "severity": rule.severity.value,
                    "count": cnt,
                    "rate": rate,
                    "ci_lower": lo,
                    "ci_upper": hi,
                }
            )

        current_scores = svc.store.get_all_ml_scores()
        current_flag_rate = counts["flagged"] / total_v if total_v > 0 else 0.0
        drift_alerts = (
            evaluate_drift(
                svc.baseline_scores,
                current_scores,
                baseline_flag_rate=svc.baseline_flag_rate,
                current_flag_rate=current_flag_rate,
            )
            if len(current_scores) >= 20
            else []
        )

        return {
            "counts": counts,
            "conservation_ok": conservation_ok,
            "latency": lat_stats,
            "per_rule": per_rule,
            "sample_size_1pct_margin": required_sample_size_for_miss_rate(0.02, 0.01),
            "drift_alerts": [a.model_dump() for a in drift_alerts],
        }

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        svc = get_services(request)
        return {
            "status": "ok",
            "policy_version": svc.policy.policy_version,
            "policy_sha256": svc.policy.content_sha256[:12],
            "auditor_version": svc.auditor.auditor_version,
            "queue_depth": svc.queue.active_depth(),
            "tier2_loaded": bool(svc.auditor.classifier and svc.auditor.classifier.is_trained),
        }

    @app.get("/policy", response_model=PolicyConfig)
    def get_policy(request: Request) -> PolicyConfig:
        return get_services(request).policy

    return app
