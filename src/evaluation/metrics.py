"""src/evaluation/metrics.py

CER and WER computation using the `jiwer` library.
All functions accept plain Python lists of strings.
"""
from __future__ import annotations

import jiwer

# Transforms applied before computing WER / CER
_WER_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.RemovePunctuation(),
    jiwer.ReduceToListOfListOfWords(),
])

_CER_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfChars(),
])


def compute_cer(predictions: list[str], references: list[str]) -> float:
    """Character Error Rate (lower is better, 0.0 = perfect)."""
    return jiwer.cer(
        references,
        predictions,
        reference_transform=_CER_TRANSFORM,
        hypothesis_transform=_CER_TRANSFORM,
    )


def compute_wer(predictions: list[str], references: list[str]) -> float:
    """Word Error Rate (lower is better, 0.0 = perfect)."""
    return jiwer.wer(
        references,
        predictions,
        reference_transform=_WER_TRANSFORM,
        hypothesis_transform=_WER_TRANSFORM,
    )


def compute_cer_wer(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Return both CER and WER in a single dict."""
    return {
        "cer": round(compute_cer(predictions, references), 4),
        "wer": round(compute_wer(predictions, references), 4),
    }