"""Versioned policy YAML loader with schema validation and canonical hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from voice_audit.domain.models import PolicyConfig, PolicyValidationError


def load_policy_from_dict(raw: dict[str, Any]) -> PolicyConfig:
    """Validate and construct a PolicyConfig from an in-memory dictionary."""
    try:
        config = PolicyConfig.model_validate(raw)
    except Exception as exc:
        raise PolicyValidationError(f"Invalid policy configuration: {exc}") from exc

    rule_ids = [r.id for r in config.rules]
    if len(rule_ids) != len(set(rule_ids)):
        raise PolicyValidationError("Duplicate rule_id detected in policy configuration")

    canonical = json.dumps(
        config.model_dump(exclude={"content_sha256"}),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return config.model_copy(update={"content_sha256": digest})


def load_policy(path: str | Path) -> PolicyConfig:
    """Load and validate a versioned YAML policy file."""
    policy_path = Path(path)
    if not policy_path.exists():
        raise PolicyValidationError(f"Policy file not found: {policy_path}")
    try:
        raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PolicyValidationError(f"Malformed YAML in {policy_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyValidationError(f"Policy YAML root must be a mapping in {policy_path}")
    return load_policy_from_dict(raw)
