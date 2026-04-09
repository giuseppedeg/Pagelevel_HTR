"""src/evaluation/evaluator.py

Runs a loaded model on the test split and saves predictions + metrics.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.evaluation.metrics import compute_cer_wer
from src.utils.logger import get_logger

log = get_logger(__name__)


class Evaluator:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.reports_dir = Path(cfg["outputs"]["reports_dir"])
        self.preds_dir   = Path(cfg["outputs"]["predictions_dir"])
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.preds_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        model,
        test_samples: list[dict],
        model_name: str,
    ) -> dict[str, float]:
        """
        Evaluate model on test_samples, write predictions CSV and metrics JSON.
        Returns the metrics dict.
        """
        preds, refs = [], []
        rows = []

        log.info(f"[Evaluator] Running {model_name} on {len(test_samples)} test samples …")
        for sample in test_samples:
            pred = model.predict(sample["image_path"])
            ref  = sample["text"]
            preds.append(pred)
            refs.append(ref)
            sample_metrics = compute_cer_wer([pred], [ref])
            rows.append({
                "image":       sample["image_path"],
                "reference":   ref,
                "prediction":  pred,
                "cer":         sample_metrics["cer"],
                "wer":         sample_metrics["wer"],
            })

        # Overall metrics
        metrics = compute_cer_wer(preds, refs)
        log.info(f"[Evaluator] {model_name}: CER={metrics['cer']:.4f}  WER={metrics['wer']:.4f}")

        # Save predictions CSV
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = self.preds_dir / f"{model_name}_{ts}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "reference", "prediction", "cer", "wer"])
            writer.writeheader()
            writer.writerows(rows)

        # Save metrics JSON
        metrics_path = self.reports_dir / f"{model_name}_{ts}_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump({"model": model_name, "timestamp": ts, **metrics}, f, indent=2)

        log.info(f"[Evaluator] Saved predictions → {csv_path}")
        log.info(f"[Evaluator] Saved metrics     → {metrics_path}")
        return metrics