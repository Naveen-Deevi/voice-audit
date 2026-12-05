"""Shared pytest fixtures for voice_audit tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_audit.domain.models import PolicyConfig
from voice_audit.policy.loader import load_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = REPO_ROOT / "configs" / "policy.yaml"


@pytest.fixture(scope="session")
def default_policy() -> PolicyConfig:
    """Load the repository's default policy.yaml."""
    return load_policy(DEFAULT_POLICY_PATH)
