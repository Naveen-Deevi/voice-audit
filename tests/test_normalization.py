"""Tests for normalization, checksums (Luhn/Verhoeff/PAN), and synthetic datagen."""

from __future__ import annotations

from pathlib import Path

from voice_audit.datagen.adversarial import build_adversarial_dataset, build_malformed_inputs
from voice_audit.datagen.generator import generate_dataset, load_jsonl, save_jsonl
from voice_audit.domain.models import PolicyConfig
from voice_audit.ingest.queue import InMemoryWorkQueue
from voice_audit.normalize.checksums import (
    is_valid_luhn,
    is_valid_pan,
    is_valid_verhoeff,
    make_luhn_valid,
    make_verhoeff_valid,
)
from voice_audit.normalize.text import extract_digit_sequences, normalize_text
from voice_audit.pipeline.auditor import CallAuditor
from voice_audit.pipeline.worker import WorkerPool


def test_luhn_and_verhoeff_roundtrip_and_tamper() -> None:
    card = make_luhn_valid("453201511283036")
    assert len(card) == 16
    assert is_valid_luhn(card)
    tampered_card = card[:-1] + str((int(card[-1]) + 1) % 10)
    assert not is_valid_luhn(tampered_card)

    aadhaar = make_verhoeff_valid("48291038472")
    assert len(aadhaar) == 12
    assert is_valid_verhoeff(aadhaar)
    tampered_aadhaar = aadhaar[:-1] + str((int(aadhaar[-1]) + 1) % 10)
    assert not is_valid_verhoeff(tampered_aadhaar)
    assert not is_valid_verhoeff("1" + aadhaar[1:])


def test_pan_validation() -> None:
    assert is_valid_pan("ABCDE1234F")
    assert not is_valid_pan("ABCD12345F")
    assert not is_valid_pan("1234567890")


def test_normalize_text_hinglish_and_whitespace() -> None:
    raw = "  Kripya\u00a0apna   OTP batayein\u2014call   mat kijiye! "
    norm = normalize_text(raw)
    assert "please" in norm
    assert "tell" in norm
    assert "do not" in norm
    assert normalize_text(norm) == norm


def test_extract_digit_sequences_spoken_and_spaced() -> None:
    card = make_luhn_valid("411111111111111")
    spaced = " ".join(card[i : i + 4] for i in range(0, 16, 4))
    assert card in extract_digit_sequences(f"Please do check card {spaced}")

    aadhaar = make_verhoeff_valid("48291038472")
    words = {
        "0": "zero",
        "1": "one",
        "2": "two",
        "3": "three",
        "4": "four",
        "5": "five",
        "6": "six",
        "7": "seven",
        "8": "eight",
        "9": "nine",
    }
    spoken = " ".join(words[c] for c in aadhaar)
    assert aadhaar in extract_digit_sequences(f"Aadhaar is {spoken} confirmed")


def test_datagen_splits_are_disjoint_and_deterministic() -> None:
    dev1 = generate_dataset(50, seed=101, bank="A", prefix="dev")
    dev2 = generate_dataset(50, seed=101, bank="A", prefix="dev")
    held = generate_dataset(50, seed=202, bank="B", prefix="heldout")
    assert dev1 == dev2
    assert {c.transcript.call_id for c in dev1}.isdisjoint({c.transcript.call_id for c in held})
    assert len(build_adversarial_dataset()) >= 8
    assert len(build_malformed_inputs()) >= 6


def test_jsonl_roundtrip_and_in_memory_queue(tmp_path: Path, default_policy: PolicyConfig) -> None:
    calls = generate_dataset(10, seed=101, bank="A", prefix="mem")
    path = tmp_path / "calls.jsonl"
    save_jsonl(calls, path)
    loaded = load_jsonl(path)
    assert loaded == calls

    mem_q = InMemoryWorkQueue(max_queue_depth=100)
    accepted, skipped = mem_q.enqueue_batch(
        [(c.transcript.call_id, c.transcript.model_dump_json()) for c in loaded]
    )
    assert accepted == 10
    assert skipped == 0
    WorkerPool(mem_q, CallAuditor(default_policy), num_workers=2).drain()
    assert mem_q.active_depth() == 0
