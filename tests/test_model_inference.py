"""tests/test_model_inference.py

Smoke tests for TrOCR and Donut inference (no GPU required).
These tests mock the HuggingFace model so they run in CI without weights.

Run with:  pytest tests/test_model_inference.py -v
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ── Shared minimal config ─────────────────────────────────────────────────────

BASE_CFG = {
    "data": {
        "raw_dir": "data/",
        "images_subdir": "images",
        "annotations_txt_subdir": "annotation_txt",
        "annotations_pdf_subdir": "annotation_PDF",
        "processed_dir": "datasets_htr/",
        "splits": {"train": 0.8, "val": 0.1, "test": 0.1},
        "seed": 42,
        "image_extensions": [".png", ".jpg"],
        "annotation_source": "txt",
    },
    "model": {
        "name": "trocr_donut",
        "trocr": {
            "enabled": True,
            "checkpoint": "microsoft/trocr-base-printed",
            "max_new_tokens": 64,
            "image_size": [384, 384],
        },
        "donut": {
            "enabled": True,
            "checkpoint": "naver-clova-ix/donut-base",
            "task_prompt": "<s_htr>",
            "max_length": 64,
            "image_size": [640, 480],
        },
    },
    "training": {
        "epochs": 1,
        "batch_size": 1,
        "learning_rate": 5e-5,
        "fp16": False,
    },
    "augmentation": {"enabled": False},
    "logging": {"use_wandb": False, "use_tensorboard": False},
    "outputs": {
        "checkpoints_dir": "outputs/checkpoints",
        "predictions_dir": "outputs/predictions",
        "reports_dir":     "outputs/reports",
    },
}


def _make_tiny_image(tmp_path: Path) -> Path:
    img_path = tmp_path / "test_page.png"
    Image.new("RGB", (64, 64), color=(200, 200, 200)).save(img_path)
    return img_path


# ── TrOCR smoke test ─────────────────────────────────────────────────────────

class TestTrOCRModel:
    def test_predict_returns_string(self, tmp_path):
        from src.models.trocr_donut import TrOCRModel

        img_path = _make_tiny_image(tmp_path)
        model = TrOCRModel(BASE_CFG)

        # Mock processor and model so no weights are downloaded
        mock_processor = MagicMock()
        mock_processor.return_value.pixel_values = torch.zeros(1, 3, 384, 384)
        mock_processor.batch_decode.return_value = ["mocked transcription"]
        mock_processor.tokenizer.pad_token_id = 1
        mock_processor.tokenizer.cls_token_id = 0
        mock_processor.tokenizer.sep_token_id = 2

        mock_hf_model = MagicMock()
        mock_hf_model.generate.return_value = torch.zeros(1, 5, dtype=torch.long)
        mock_hf_model.config = MagicMock()

        model.processor = mock_processor
        model.model     = mock_hf_model

        result = model.predict(img_path)
        assert isinstance(result, str)

    def test_evaluate_returns_metrics(self, tmp_path):
        from src.models.trocr_donut import TrOCRModel

        img_path = _make_tiny_image(tmp_path)
        samples  = [{"image_path": str(img_path), "text": "hello world"}]

        model = TrOCRModel(BASE_CFG)

        mock_processor = MagicMock()
        mock_processor.return_value.pixel_values = torch.zeros(1, 3, 384, 384)
        mock_processor.batch_decode.return_value = ["hello world"]
        mock_processor.tokenizer.pad_token_id = 1

        mock_hf_model = MagicMock()
        mock_hf_model.generate.return_value = torch.zeros(1, 5, dtype=torch.long)
        mock_hf_model.config = MagicMock()

        model.processor = mock_processor
        model.model     = mock_hf_model

        metrics = model.evaluate(samples)
        assert "cer" in metrics
        assert "wer" in metrics


# ── Donut smoke test ─────────────────────────────────────────────────────────

class TestDonutModel:
    def test_predict_returns_string(self, tmp_path):
        from src.models.trocr_donut import DonutModel

        img_path = _make_tiny_image(tmp_path)
        model    = DonutModel(BASE_CFG)

        mock_processor = MagicMock()
        mock_processor.return_value.pixel_values = torch.zeros(1, 3, 480, 640)
        mock_processor.tokenizer.return_value.input_ids = torch.zeros(1, 3, dtype=torch.long)
        mock_processor.tokenizer.pad_token_id  = 1
        mock_processor.tokenizer.eos_token_id  = 2
        mock_processor.tokenizer.unk_token_id  = 3
        mock_processor.tokenizer.eos_token     = "</s>"
        mock_processor.batch_decode.return_value = ["<s_htr>hello</s_htr>"]

        mock_hf_model = MagicMock()
        mock_hf_model.generate.return_value = MagicMock(
            sequences=torch.zeros(1, 10, dtype=torch.long)
        )
        mock_hf_model.config = MagicMock()

        model.processor = mock_processor
        model.model     = mock_hf_model

        result = model.predict(img_path)
        assert isinstance(result, str)