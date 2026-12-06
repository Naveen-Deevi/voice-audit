"""Generic CLI for batch auditing JSONL transcripts through the durable pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from voice_audit.datagen.generator import generate_dataset
from voice_audit.ingest.queue import SqliteWorkQueue
from voice_audit.judge.stub import StubJudge
from voice_audit.ml.classifier import Tier2Classifier
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool
from voice_audit.policy.loader import load_policy
from voice_audit.store.sqlite_store import SQLiteStore


def _parse_input_line(raw_line: str, line_num: int) -> tuple[str, str]:
    """Accept raw CallTranscript JSON or labeled {'transcript': {...}} JSON lines."""
    digest = hashlib.sha256(raw_line.encode("utf-8")).hexdigest()[:8]
    fallback_id = f"cli-quarantine-{line_num}-{digest}"
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError:
        return fallback_id, raw_line

    if isinstance(obj, dict) and "transcript" in obj and isinstance(obj["transcript"], dict):
        payload = obj["transcript"]
    else:
        payload = obj

    if isinstance(payload, dict):
        cid = payload.get("call_id")
        if isinstance(cid, str) and cid.strip():
            return cid.strip(), json.dumps(payload, separators=(",", ":"))
        return fallback_id, json.dumps(payload, separators=(",", ":"))
    return fallback_id, raw_line


def run_audit_cli(
    *,
    input_path: Path,
    output_path: Path,
    policy_path: Path,
    workers: int = 4,
    model_path: Path = Path("artifacts/tier2_model.pkl"),
) -> dict[str, int]:
    """Run the full durable auditing pipeline on an input JSONL file."""
    policy = load_policy(policy_path)
    if model_path.exists():
        classifier = Tier2Classifier.load(model_path)
    else:
        dev_calls = generate_dataset(1200, seed=101, bank="A", prefix="dev")
        classifier = Tier2Classifier.train(dev_calls, seed=42)
        classifier.save(model_path)

    judge = StubJudge(
        ambiguity_low=policy.defaults.ambiguity_low,
        ambiguity_high=policy.defaults.ambiguity_high,
    )
    auditor = CallAuditor(policy, classifier=classifier, judge=judge)

    items: list[tuple[str, str]] = []
    ordered_ids: list[str] = []
    with input_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            cid, payload_json = _parse_input_line(stripped, line_num)
            items.append((cid, payload_json))
            ordered_ids.append(cid)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteStore(Path(tmpdir) / "cli_audit.db")
        queue = SqliteWorkQueue(store, max_queue_depth=max(10_000, len(items) + 100))
        if items:
            queue.enqueue_batch(items)
            WorkerPool(queue, auditor, num_workers=workers, batch_size=32).drain()
        counts = store.get_counts()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        seen_ids: set[str] = set()
        with output_path.open("w", encoding="utf-8") as out_handle:
            for cid in ordered_ids:
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                verdict = store.get_verdict(cid)
                if verdict is not None:
                    out_handle.write(verdict.model_dump_json() + "\n")
        store.close()

    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice_audit.cli", description="Voice Audit CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Audit a JSONL file of call transcripts")
    audit_p.add_argument("--input", required=True, type=Path, help="Input JSONL path")
    audit_p.add_argument("--output", required=True, type=Path, help="Output verdicts JSONL path")
    audit_p.add_argument(
        "--policy", default=Path("configs/policy.yaml"), type=Path, help="Policy YAML path"
    )
    audit_p.add_argument("--workers", default=4, type=int, help="Worker thread count")
    audit_p.add_argument(
        "--model", default=Path("artifacts/tier2_model.pkl"), type=Path, help="Tier-2 model path"
    )

    args = parser.parse_args(argv)
    if args.command == "audit":
        counts = run_audit_cli(
            input_path=args.input,
            output_path=args.output,
            policy_path=args.policy,
            workers=args.workers,
            model_path=args.model,
        )
        print(
            f"Audit complete: ingested={counts['ingested']} | "
            f"PASS={counts['passed']} | FLAGGED={counts['flagged']} | "
            f"REVIEW={counts['needs_review']} | QUARANTINED={counts['quarantined']}"
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
