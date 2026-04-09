"""src/data/dataset_loaders.py

PyTorch Dataset wrappers used by TrOCR and Donut trainers.
Each wrapper takes the plain list-of-dicts produced by DatasetBuilder
and turns it into tensors the model's processor expects.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.preprocessing import load_image


# ─────────────────────────────────────────────────────────────────────────────
# TrOCR dataset
# ─────────────────────────────────────────────────────────────────────────────

class TrOCRDataset(Dataset):
    """
    Wraps the paired samples for TrOCR (encoder-decoder seq2seq).

    Applies the model's TrOCRProcessor to both image and text:
      - image  → pixel_values  (float tensor)
      - text   → labels        (long tensor, with padding → -100)
    """

    def __init__(
        self,
        samples: list[dict],
        processor: Any,
        max_target_length: int = 512,
        augment_fn: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        self.samples = samples
        self.processor = processor
        self.max_target_length = max_target_length
        self.augment_fn = augment_fn

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # ── Image ──
        img = load_image(sample["image_path"], mode="RGB")
        if self.augment_fn is not None:
            img = self.augment_fn(img)

        pixel_values = self.processor(images=img, return_tensors="pt").pixel_values
        pixel_values = pixel_values.squeeze(0)   # (C, H, W)

        # ── Text labels ──
        text = sample["text"]
        encoding = self.processor.tokenizer(
            text,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = encoding.input_ids.squeeze(0)
        # Replace padding token id with -100 so loss ignores it
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {"pixel_values": pixel_values, "labels": labels}


# ─────────────────────────────────────────────────────────────────────────────
# Donut dataset
# ─────────────────────────────────────────────────────────────────────────────

DONUT_TASK_START_TOKEN = "<s_htr>"
DONUT_TASK_END_TOKEN   = "</s_htr>"


class DonutDataset(Dataset):
    """
    Wraps paired samples for Donut (vision-encoder-decoder, task-prompt driven).

    Label format:  <s_htr>{transcription}</s_htr><eos>
    The task start token is also fed as the decoder_input_ids prompt.
    """

    def __init__(
        self,
        samples: list[dict],
        processor: Any,
        model: Any,
        max_length: int = 512,
        augment_fn: Callable[[Image.Image], Image.Image] | None = None,
        task_start_token: str = DONUT_TASK_START_TOKEN,
        task_end_token: str   = DONUT_TASK_END_TOKEN,
    ) -> None:
        self.samples          = samples
        self.processor        = processor
        self.model            = model
        self.max_length       = max_length
        self.augment_fn       = augment_fn
        self.task_start_token = task_start_token
        self.task_end_token   = task_end_token

        # Derive image size from processor config
        img_size = processor.feature_extractor.size
        # Donut processor stores size as {"height": H, "width": W} or (H, W)
        if isinstance(img_size, dict):
            self.img_h = img_size.get("height", 1280)
            self.img_w = img_size.get("width",  960)
        else:
            self.img_h, self.img_w = img_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # ── Image ──
        img = load_image(sample["image_path"], mode="RGB")
        if self.augment_fn is not None:
            img = self.augment_fn(img)

        pixel_values = self.processor(
            img, return_tensors="pt"
        ).pixel_values.squeeze(0)   # (C, H, W)

        # ── Target sequence ──
        target_seq = (
            f"{self.task_start_token}"
            f"{sample['text']}"
            f"{self.task_end_token}"
            f"{self.processor.tokenizer.eos_token}"
        )
        encoding = self.processor.tokenizer(
            target_seq,
            add_special_tokens=False,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = encoding.input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        # NOTE: decoder_input_ids is intentionally NOT returned here.
        # During training, VisionEncoderDecoderModel shifts labels right
        # internally to produce decoder inputs (teacher forcing).
        # Passing decoder_input_ids separately with shape [1] causes a
        # batch size mismatch against labels of shape [max_length].
        # decoder_input_ids is only needed at inference time (see predict()).
        return {
            "pixel_values": pixel_values,
            "labels":       labels,
        }