"""tests/test_metrics.py

Unit tests for CER / WER metric functions.
Run with:  pytest tests/test_metrics.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import compute_cer, compute_cer_wer, compute_wer


def test_perfect_match():
    preds = ["hello world", "the quick brown fox"]
    refs  = ["hello world", "the quick brown fox"]
    assert compute_cer(preds, refs) == pytest.approx(0.0, abs=1e-4)
    assert compute_wer(preds, refs) == pytest.approx(0.0, abs=1e-4)


def test_total_mismatch():
    preds = ["aaaa"]
    refs  = ["bbbb"]
    # All characters are wrong → CER should be 1.0
    assert compute_cer(preds, refs) == pytest.approx(1.0, abs=0.01)


def test_one_word_error():
    preds = ["hello world"]
    refs  = ["hello earth"]
    # 1 word wrong out of 2 → WER = 0.5
    assert compute_wer(preds, refs) == pytest.approx(0.5, abs=0.01)


def test_empty_prediction():
    preds = [""]
    refs  = ["hello world"]
    # Empty prediction → WER should be 1.0 (all words deleted)
    assert compute_wer(preds, refs) == pytest.approx(1.0, abs=0.01)


def test_compute_cer_wer_returns_dict():
    result = compute_cer_wer(["hello"], ["hello"])
    assert "cer" in result
    assert "wer" in result
    assert isinstance(result["cer"], float)
    assert isinstance(result["wer"], float)


def test_batch_metrics():
    preds = ["good prediction", "another test"]
    refs  = ["good prediction", "another text"]
    metrics = compute_cer_wer(preds, refs)
    assert 0.0 <= metrics["cer"] <= 1.0
    assert 0.0 <= metrics["wer"] <= 1.0