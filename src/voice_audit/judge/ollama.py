"""Optional local Ollama LLM Judge with strict JSON schema validation and safe fallback."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from voice_audit.domain.models import CallTranscript, PolicyConfig, Tier, Violation
from voice_audit.judge.base import Judge, JudgeResult


class _OllamaPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    escalate_to_human: bool = False
    rationale: str = Field(min_length=1)
    flagged_rules: list[str] = Field(default_factory=list)


class OllamaJudge(Judge):
    """Local Ollama LLM Judge with timeouts, retries, strict schema validation, and fallback."""

    def __init__(
        self,
        policy: PolicyConfig,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 5.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        self.policy = policy
        resolved_url = (
            base_url
            if base_url is not None
            else os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        self.base_url = resolved_url.rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = client

    def _build_prompt(
        self,
        transcript: CallTranscript,
        candidate_violations: list[Violation],
        ml_scores: dict[str, float] | None,
    ) -> str:
        turns_text = "\n".join(
            f"[{i}] {t.speaker.value.upper()}: {t.text}" for i, t in enumerate(transcript.turns)
        )
        candidates = [v.rule_id for v in candidate_violations]
        return (
            "You are a compliance auditor. Return STRICT JSON only with keys: "
            '{"flagged_rules": ["R05"], "escalate_to_human": false, "rationale": "..."}. '
            f"Candidate rules: {candidates}. ML scores: {ml_scores or {}}.\n"
            f"Transcript:\n{turns_text}"
        )

    def _call_once(self, prompt: str) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
        url = f"{self.base_url}/api/generate"
        if self._client is not None:
            resp = self._client.post(url, json=body, timeout=self.timeout_seconds)
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, json=body)
                resp.raise_for_status()
                data = resp.json()
        if not isinstance(data, dict) or "response" not in data:
            raise ValueError("Missing 'response' field in Ollama JSON response")
        return str(data["response"])

    def evaluate(
        self,
        transcript: CallTranscript,
        candidate_violations: list[Violation],
        ml_scores: dict[str, float] | None = None,
    ) -> JudgeResult:
        prompt = self._build_prompt(transcript, candidate_violations, ml_scores)
        last_error: Exception | None = None

        for _ in range(self.max_retries + 1):
            try:
                raw_text = self._call_once(prompt)
                parsed = _OllamaPayload.model_validate(json.loads(raw_text))
                valid_rule_ids = {r.id for r in self.policy.rules}
                filtered_rules = [r for r in parsed.flagged_rules if r in valid_rule_ids]
                existing_ids = {v.rule_id for v in candidate_violations}
                new_violations: list[Violation] = []
                for rule_id in filtered_rules:
                    if rule_id not in existing_ids:
                        rule = self.policy.get_rule(rule_id)
                        if rule is not None and rule.enabled:
                            new_violations.append(
                                Violation(
                                    call_id=transcript.call_id,
                                    rule_id=rule_id,
                                    severity=rule.severity,
                                    turn_index=None,
                                    evidence_span=transcript.turns[-1].text[:300],
                                    confidence=0.75,
                                    tier=Tier.LLM,
                                    explanation=(
                                        f"OllamaJudge flagged {rule_id}: {parsed.rationale}"
                                    ),
                                )
                            )
                return JudgeResult(
                    confirmed_rule_ids=sorted(existing_ids | set(filtered_rules)),
                    new_violations=new_violations,
                    escalate_to_human=parsed.escalate_to_human,
                    rationale=parsed.rationale,
                    model_name=self.model,
                    fallback_used=False,
                )
            except Exception as exc:
                last_error = exc

        return JudgeResult(
            confirmed_rule_ids=[v.rule_id for v in candidate_violations],
            new_violations=[],
            escalate_to_human=True,
            rationale=f"OllamaJudge fallback to human review due to error: {last_error}",
            model_name=self.model,
            fallback_used=True,
        )
