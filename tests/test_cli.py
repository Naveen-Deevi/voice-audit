"""Tests for the generic voice_audit.cli module."""

from __future__ import annotations

import json
from pathlib import Path

from voice_audit.cli import main
from voice_audit.datagen.generator import generate_dataset
from voice_audit.domain.models import AuditStatus, AuditVerdict


def test_cli_audit_mixed_raw_labeled_and_malformed(tmp_path: Path) -> None:
    calls = generate_dataset(4, seed=101, bank="A", prefix="cli")
    in_file = tmp_path / "mixed.jsonl"
    out_file = tmp_path / "verdicts.jsonl"
    model_file = tmp_path / "tier2.pkl"

    lines = [
        # Raw CallTranscript JSON
        calls[0].transcript.model_dump_json(),
        # Labeled format {"transcript": {...}}
        json.dumps(
            {"transcript": calls[1].transcript.model_dump(mode="json"), "expected_rules": []}
        ),
        # Malformed JSON line -> must be quarantined, never crash
        "{corrupt-json-line",
        # Empty turns -> quarantined
        json.dumps({"call_id": "cli-bad-empty", "turns": []}),
    ]
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = main(
        [
            "audit",
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--workers",
            "2",
            "--model",
            str(model_file),
        ]
    )
    assert rc == 0
    verdict_lines = [ln for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(verdict_lines) == 4
    verdicts = [AuditVerdict.model_validate_json(ln) for ln in verdict_lines]
    quarantined = [v for v in verdicts if v.status == AuditStatus.ERROR_QUARANTINED]
    assert len(quarantined) == 2
