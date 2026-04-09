#!/usr/bin/env python
"""scripts/predict.py

Run inference on a single image with a trained checkpoint.

Usage
-----
    python scripts/predict.py \
        --config  configs/trocr_donut.yaml \
        --model   trocr \
        --ckpt    outputs/checkpoints/trocr_donut/trocr/best \
        --image   data/images/subfolder/page_001.jpg
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.io_utils import load_yaml
from src.utils.logger import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict transcription for a single image.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model",  required=True, choices=["trocr", "donut"])
    parser.add_argument("--ckpt",   required=True, help="Path to saved checkpoint directory.")
    parser.add_argument("--image",  required=True, help="Path to the image file.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    if cfg["model"]["name"] == "trocr_donut":
        if args.model == "trocr":
            from src.models.trocr_donut import TrOCRModel
            model = TrOCRModel(cfg)
        else:
            from src.models.trocr_donut import DonutModel
            model = DonutModel(cfg)
    else:
        raise ValueError(f"Unknown model: {cfg['model']['name']!r}")

    model.load_checkpoint(args.ckpt)
    transcription = model.predict(args.image)

    print("\n" + "─" * 60)
    print(f"Image : {args.image}")
    print(f"Model : {args.model}")
    print("─" * 60)
    print(transcription)
    print("─" * 60 + "\n")


if __name__ == "__main__":
    main()