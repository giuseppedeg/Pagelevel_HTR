"""src/data/dataset_builder.py

Crawls the raw data directory, pairs every image with its annotation,
and produces deterministic train / val / test splits saved to disk as
HuggingFace Datasets (Arrow format).

Usage
-----
    from src.data.dataset_builder import DatasetBuilder
    builder = DatasetBuilder(cfg)
    builder.build()          # reads data/, writes datasets_split/
    splits = builder.load()  # returns {"train": Dataset, "val": Dataset, "test": Dataset}
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.utils.io_utils import read_annotation
from src.utils.logger import get_logger

log = get_logger(__name__)


class DatasetBuilder:
    """Pairs images with annotations and produces reproducible splits."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        data_cfg = cfg["data"]

        self.raw_dir      = Path(data_cfg["raw_dir"])
        self.img_dir      = self.raw_dir / data_cfg["images_subdir"]
        self.txt_dir      = self.raw_dir / data_cfg["annotations_txt_subdir"]
        self.pdf_dir      = self.raw_dir / data_cfg["annotations_pdf_subdir"]
        self.processed    = Path(data_cfg["processed_dir"])
        self.splits_ratio = data_cfg["splits"]          # {train: 0.8, val: 0.1, test: 0.1}
        self.seed         = data_cfg.get("seed", 42)
        self.img_exts     = {e.lower() for e in data_cfg.get("image_extensions",
                             [".jpg", ".jpeg", ".png", ".tif", ".tiff"])}
        self.ann_source   = data_cfg.get("annotation_source", "txt")  # "txt" | "pdf"

    # ── Public API ────────────────────────────────────────────────────────────

    def build(self, force: bool = False) -> None:
        """Pair images with annotations, split, and save to disk."""
        manifest_path = self.processed / "manifest.json"
        if manifest_path.exists() and not force:
            log.info(f"Dataset already built at {self.processed}. Pass force=True to rebuild.")
            return

        pairs = self._collect_pairs()
        log.info(f"Found {len(pairs)} image-annotation pairs.")

        splits = self._split(pairs)
        for split_name, items in splits.items():
            log.info(f"  {split_name}: {len(items)} samples")

        self.processed.mkdir(parents=True, exist_ok=True)
        for split_name, items in splits.items():
            split_dir = self.processed / split_name
            split_dir.mkdir(exist_ok=True)
            out_path = split_dir / "pairs.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=2, ensure_ascii=False)
            log.info(f"Saved {split_name} manifest → {out_path}")

        # Save overall manifest
        summary = {k: len(v) for k, v in splits.items()}
        summary["total"] = len(pairs)
        with open(manifest_path, "w") as f:
            json.dump(summary, f, indent=2)
        log.info(f"Dataset build complete. Summary: {summary}")

    def load(self) -> dict[str, list[dict]]:
        """Load already-built splits from disk as plain Python lists of dicts."""
        splits = {}
        for split_name in ("train", "val", "test"):
            path = self.processed / split_name / "pairs.json"
            if not path.exists():
                raise FileNotFoundError(
                    f"Split '{split_name}' not found at {path}. Run build() first."
                )
            with open(path, encoding="utf-8") as f:
                splits[split_name] = json.load(f)
        return splits

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _collect_pairs(self) -> list[dict]:
        """Walk the images directory and find a matching annotation for each image."""
        pairs: list[dict] = []
        missing: list[str] = []

        for img_path in sorted(self.img_dir.rglob("*")):
            if img_path.suffix.lower() not in self.img_exts:
                continue
            if not img_path.is_file():
                continue

            # Relative path from images root (preserves sub-folder structure)
            rel = img_path.relative_to(self.img_dir)
            
            # Try preferred annotation source first, then fallback
            ann_path = self._find_annotation(rel)
            if ann_path is None:
                missing.append(str(img_path))
                continue

            # Read annotation text eagerly so we can filter empty ones
            try:
                text = read_annotation(ann_path)
            except Exception as exc:
                log.warning(f"Cannot read annotation {ann_path}: {exc}")
                missing.append(str(img_path))
                continue

            if not text:
                log.warning(f"Empty annotation for {img_path}, skipping.")
                continue
            
            rel = img_path.relative_to(self.img_dir).with_suffix("")
            pairs.append({
                "image_path": str(img_path),
                "annotation_path": str(ann_path),
                "text": text,
                "stem": str(rel),   # useful for grouping / debugging
            })

        if missing:
            log.warning(f"{len(missing)} images had no matching annotation and were skipped.")
            for p in missing[:10]:
                log.warning(f"  Missing annotation: {p}")
            if len(missing) > 10:
                log.warning(f"  … and {len(missing) - 10} more.")

        return pairs

    def _find_annotation(self, rel_stem: Path) -> Path | None:
        """Return the annotation path for a relative stem, or None if not found."""
        sources = (
            [(self.txt_dir / rel_stem).with_suffix(".txt"),
             (self.pdf_dir / rel_stem).with_suffix(".pdf")]
            if self.ann_source == "txt"
            else
            [(self.pdf_dir / rel_stem).with_suffix(".pdf"),
             (self.txt_dir / rel_stem).with_suffix(".txt")]
        )
        for candidate in sources:
            if candidate.exists():
                return candidate
        return None

    def _split(self, pairs: list[dict]) -> dict[str, list[dict]]:
        """Deterministic random split into train / val / test."""
        rng = random.Random(self.seed)
        shuffled = pairs.copy()
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_train = int(n * self.splits_ratio["train"])
        n_val   = int(n * self.splits_ratio["val"])

        return {
            "train": shuffled[:n_train],
            "val":   shuffled[n_train : n_train + n_val],
            "test":  shuffled[n_train + n_val :],
        }