#!/usr/bin/env python
"""scripts/evaluate.py

Load a saved checkpoint and run evaluation on the test split.

Usage
-----
    # Evaluate TrOCR from its best checkpoint
    python scripts/evaluate.py \
        --config  configs/trocr_donut.yaml \
        --model   trocr \
        --ckpt    outputs/checkpoints/trocr_donut/trocr/best

    # Evaluate Donut
    python scripts/evaluate.py \
        --config  configs/trocr_donut.yaml \
        --model   donut \
        --ckpt    outputs/checkpoints/trocr_donut/donut/best

    # Evaluate both (pass two --ckpt values in trocr,donut order)
    python scripts/evaluate.py \
        --config  configs/trocr_donut.yaml \
        --model   both \
        --ckpt    outputs/checkpoints/trocr_donut/trocr/best \
        --ckpt2   outputs/checkpoints/trocr_donut/donut/best
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_builder import DatasetBuilder
from src.evaluation.evaluator import Evaluator
from src.utils.io_utils import load_yaml
from src.utils.logger import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained HTR model.")
    parser.add_argument("--config", required=True,  help="Path to model YAML config.")
    parser.add_argument(
        "--model",
        default="both",
        choices=["trocr", "donut", "both"],
    )
    parser.add_argument("--ckpt",  default=None, help="Checkpoint path (TrOCR or first model).")
    parser.add_argument("--ckpt2", default=None, help="Second checkpoint path (Donut, when --model=both).")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    # ── Load test split ──────────────────────────────────────────────────────
    builder = DatasetBuilder(cfg)
    splits  = builder.load()
    test_samples = splits["test"]
    log.info(f"Test samples: {len(test_samples)}")

    evaluator = Evaluator(cfg)

    # ── Dispatch ─────────────────────────────────────────────────────────────
    if cfg["model"]["name"] == "trocr_donut":
        from src.models.trocr_donut import TrOCRModel, DonutModel

        if args.model in ("trocr", "both"):
            trocr = TrOCRModel(cfg)
            ckpt  = args.ckpt or (
                Path(cfg["outputs"]["checkpoints_dir"]) / "trocr_donut" / "trocr" / "best"
            )
            trocr.load_checkpoint(ckpt)
            evaluator.run(trocr, test_samples, "trocr")

        if args.model in ("donut", "both"):
            donut = DonutModel(cfg)
            ckpt  = args.ckpt2 or args.ckpt or (
                Path(cfg["outputs"]["checkpoints_dir"]) / "trocr_donut" / "donut" / "best"
            )
            donut.load_checkpoint(ckpt)
            evaluator.run(donut, test_samples, "donut")
    else:
        raise ValueError(f"Unknown model name: {cfg['model']['name']!r}")


if __name__ == "__main__":
    main()