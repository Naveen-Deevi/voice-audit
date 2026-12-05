"""Synthetic and adversarial transcript generators."""

from voice_audit.datagen.adversarial import build_adversarial_dataset, build_malformed_inputs
from voice_audit.datagen.generator import (
    LabeledCall,
    generate_dataset,
    iter_scale_calls,
    save_jsonl,
)

__all__ = [
    "LabeledCall",
    "build_adversarial_dataset",
    "build_malformed_inputs",
    "generate_dataset",
    "iter_scale_calls",
    "save_jsonl",
]
