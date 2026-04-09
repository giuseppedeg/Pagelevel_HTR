#!/usr/bin/env python
"""scripts/train.py

Fine-tune a model defined in a YAML config.

Usage
-----
    # Train the full TrOCR + Donut baseline
    python scripts/train.py --config configs/trocr_donut.yaml

    # Train only TrOCR
    python scripts/train.py --config configs/trocr_donut.yaml --model trocr

    # Train only Donut
    python scripts/train.py --config configs/trocr_donut.yaml --model donut
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_builder import DatasetBuilder
from src.utils.io_utils import load_yaml
from src.utils.logger import get_logger, setup_wandb

log = get_logger(__name__, log_file=f"logs/training_general.log")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an HTR model.")
    parser.add_argument("--config", required=True,  help="Path to model YAML config.")
    parser.add_argument(
        "--model",
        default="both",
        choices=["trocr", "donut", "both"],
        help="Which sub-model to train (default: both).",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    
    setup_wandb(cfg, cfg["model"]["name"])

    # ── Load splits ──────────────────────────────────────────────────────────
    builder = DatasetBuilder(cfg)
    splits  = builder.load()
    log.info(
        f"Splits loaded — train: {len(splits['train'])}  "
        f"val: {len(splits['val'])}  test: {len(splits['test'])}"
    )

    # ── Output dir ───────────────────────────────────────────────────────────
    ckpt_base = Path(cfg["outputs"]["checkpoints_dir"]) / cfg["model"]["name"]
    ckpt_base.mkdir(parents=True, exist_ok=True)

    # ── Dispatch to the right model ──────────────────────────────────────────
    model_name = cfg["model"]["name"]

    if model_name == "trocr_donut":
        from src.models.trocr_donut import TrOCRDonutBaseline

        # Temporarily patch config to enable only the requested sub-model
        if args.model == "trocr":
            cfg["model"]["donut"]["enabled"] = False
        elif args.model == "donut":
            cfg["model"]["trocr"]["enabled"] = False

        baseline = TrOCRDonutBaseline(cfg)
        baseline.train(splits["train"], splits["val"], ckpt_base)
    else:
        raise ValueError(f"Unknown model name in config: {model_name!r}")

    log.info("Training complete.")


if __name__ == "__main__":
    main()