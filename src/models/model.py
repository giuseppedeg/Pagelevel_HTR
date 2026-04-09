"""src/models/base_model.py

Abstract base class that every HTR model must implement.
Keeps train.py / evaluate.py fully model-agnostic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseHTRModel(ABC):
    """Common interface for all HTR models in this project."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    @abstractmethod
    def train(
        self,
        train_samples: list[dict],
        val_samples: list[dict],
        output_dir: str | Path,
    ) -> None:
        """Fine-tune the model and save checkpoints to output_dir."""

    @abstractmethod
    def evaluate(self, test_samples: list[dict]) -> dict[str, float]:
        """
        Run the model on test_samples and return metric dict.
        At minimum: {"CER": float, "WER": float}
        """

    @abstractmethod
    def predict(self, image_path: str | Path) -> str:
        """Return the transcription string for a single image."""

    @abstractmethod
    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Load a saved checkpoint for inference."""