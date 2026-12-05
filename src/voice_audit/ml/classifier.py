"""Tier-2 calibrated lightweight ML classifier."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from voice_audit.datagen.generator import LabeledCall
from voice_audit.domain.models import CallTranscript, PolicyConfig, Speaker, Tier, Violation
from voice_audit.normalize.text import normalize_text

SOFT_RULES: tuple[str, ...] = ("R05", "R06", "R09")


def transcript_to_ml_text(call: CallTranscript) -> str:
    """Serialize normalized speaker-tagged turns for Tier-2 TF-IDF classification."""
    parts: list[str] = []
    for turn in call.turns:
        tag = "AG" if turn.speaker == Speaker.AGENT else "CU"
        parts.append(f"{tag}:{normalize_text(turn.text)}")
    return " | ".join(parts)


class Tier2Classifier:
    """Calibrated multi-label TF-IDF + LogisticRegression classifier for soft rules."""

    def __init__(
        self,
        vectorizer: TfidfVectorizer | None = None,
        models: dict[str, Any] | None = None,
        rules: tuple[str, ...] = SOFT_RULES,
    ) -> None:
        self.vectorizer = vectorizer
        self.models: dict[str, Any] = models or {}
        self.rules = rules

    @property
    def is_trained(self) -> bool:
        return self.vectorizer is not None and len(self.models) > 0

    @classmethod
    def train(
        cls,
        dataset: list[LabeledCall],
        *,
        seed: int = 42,
        rules: tuple[str, ...] = SOFT_RULES,
    ) -> Tier2Classifier:
        """Train calibrated binary classifiers per soft rule deterministically."""
        texts = [transcript_to_ml_text(item.transcript) for item in dataset]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=4000,
            min_df=2,
            sublinear_tf=True,
        )
        x_mat = vectorizer.fit_transform(texts)

        models: dict[str, Any] = {}
        for rule_id in rules:
            y = np.array([1 if rule_id in item.expected_rules else 0 for item in dataset])
            pos_count = int(y.sum())
            neg_count = int(len(y) - pos_count)
            if pos_count < 2 or neg_count < 2:
                continue
            base = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
            cv_folds = min(3, pos_count, neg_count)
            if cv_folds >= 2:
                clf: Any = CalibratedClassifierCV(base, method="sigmoid", cv=cv_folds)
                clf.fit(x_mat, y)
            else:
                base.fit(x_mat, y)
                clf = base
            models[rule_id] = clf

        return cls(vectorizer=vectorizer, models=models, rules=rules)

    def predict_batch(self, calls: list[CallTranscript]) -> list[dict[str, float]]:
        """Predict calibrated probabilities for each soft rule over a batch of calls."""
        if not self.is_trained or not calls:
            return [{} for _ in calls]
        assert self.vectorizer is not None
        texts = [transcript_to_ml_text(c) for c in calls]
        x_mat = self.vectorizer.transform(texts)

        per_rule_probs: dict[str, np.ndarray[Any, np.dtype[Any]]] = {}
        for rule_id, model in self.models.items():
            probs = model.predict_proba(x_mat)[:, 1]
            per_rule_probs[rule_id] = probs

        results: list[dict[str, float]] = []
        for idx in range(len(calls)):
            results.append(
                {rule_id: float(probs[idx]) for rule_id, probs in per_rule_probs.items()}
            )
        return results

    def predict_one(self, call: CallTranscript) -> dict[str, float]:
        """Predict calibrated probabilities for a single transcript."""
        return self.predict_batch([call])[0]

    def score_to_violations(
        self,
        call: CallTranscript,
        scores: dict[str, float],
        policy: PolicyConfig,
        *,
        existing_rule_ids: set[str],
    ) -> list[Violation]:
        """Convert high-confidence Tier-2 scores into Violation records if not already flagged."""
        threshold = policy.defaults.ml_flag_threshold
        violations: list[Violation] = []
        for rule_id, prob in sorted(scores.items()):
            if prob >= threshold and rule_id not in existing_rule_ids:
                rule = policy.get_rule(rule_id)
                if rule is None or not rule.enabled:
                    continue
                last_agent_idx = max(
                    (i for i, t in enumerate(call.turns) if t.speaker == Speaker.AGENT),
                    default=0,
                )
                violations.append(
                    Violation(
                        call_id=call.call_id,
                        rule_id=rule_id,
                        severity=rule.severity,
                        turn_index=last_agent_idx,
                        evidence_span=call.turns[last_agent_idx].text[:300],
                        confidence=round(prob, 4),
                        tier=Tier.CLASSIFIER,
                        explanation=(
                            f"Tier-2 calibrated classifier flagged {rule_id} "
                            f"(p={prob:.3f} >= {threshold:.2f})."
                        ),
                    )
                )
        return violations

    def save(self, path: str | Path) -> None:
        """Persist trained vectorizer and calibrated models deterministically."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as handle:
            pickle.dump(
                {"vectorizer": self.vectorizer, "models": self.models, "rules": self.rules},
                handle,
                protocol=4,
            )

    @classmethod
    def load(cls, path: str | Path) -> Tier2Classifier:
        """Load persisted Tier-2 model artifact."""
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        return cls(
            vectorizer=payload["vectorizer"],
            models=payload["models"],
            rules=tuple(payload["rules"]),
        )
