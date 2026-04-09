#!/usr/bin/env python
"""scripts/build_dataset.py

Pairs images with annotations, checks integrity, and writes
train / val / test splits to datasets_htr/.

Usage
-----
    python scripts/build_dataset.py                          # uses configs/base.yaml
    python scripts/build_dataset.py --config configs/base.yaml
    python scripts/build_dataset.py --force                  # rebuild even if exists
"""
import argparse
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_builder import DatasetBuilder
from src.utils.io_utils import load_yaml
from src.utils.logger import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HTR dataset splits.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--force",  action="store_true", help="Rebuild even if splits already exist.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    log.info(f"Loaded config from {args.config}")

    builder = DatasetBuilder(cfg)
    builder.build(force=args.force)

    # Quick sanity check
    splits = builder.load()
    for name, items in splits.items():
        log.info(f"  {name:5s}: {len(items):4d} samples")
        if items:
            log.info(f"           Example: {items[0]['image_path']}")


if __name__ == "__main__":
    main()