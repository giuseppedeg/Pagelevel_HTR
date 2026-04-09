"""tests/test_dataset_builder.py

Unit tests for DatasetBuilder using a tiny synthetic dataset.
Run with:  pytest tests/test_dataset_builder.py -v
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_builder import DatasetBuilder


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_dummy_dataset(root: Path, n: int = 20) -> None:
    """Create n fake image+annotation pairs under root/."""
    for i in range(n):
        subfolder = f"sub{i % 3}"  # spread across 3 sub-folders

        # Fake image (1×1 white PNG)
        img_dir = root / "images" / subfolder
        img_dir.mkdir(parents=True, exist_ok=True)
        img_path = img_dir / f"page_{i:03d}.png"
        # Write minimal valid PNG bytes
        import struct, zlib
        def make_png():
            header   = b'\x89PNG\r\n\x1a\n'
            ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
            ihdr_crc  = zlib.crc32(b'IHDR' + ihdr_data)
            ihdr      = struct.pack(">I", 13) + b'IHDR' + ihdr_data + struct.pack(">I", ihdr_crc)
            idat_data = zlib.compress(b'\x00\xff\xff\xff')
            idat_crc  = zlib.crc32(b'IDAT' + idat_data)
            idat      = struct.pack(">I", len(idat_data)) + b'IDAT' + idat_data + struct.pack(">I", idat_crc)
            iend_crc  = zlib.crc32(b'IEND')
            iend      = struct.pack(">I", 0) + b'IEND' + struct.pack(">I", iend_crc)
            return header + ihdr + idat + iend
        img_path.write_bytes(make_png())

        # Fake annotation
        txt_dir  = root / "annotation_txt" / subfolder
        txt_dir.mkdir(parents=True, exist_ok=True)
        (txt_dir / f"page_{i:03d}.txt").write_text(
            f"Sample transcription number {i}.", encoding="utf-8"
        )


@pytest.fixture
def tmp_dataset(tmp_path):
    _make_dummy_dataset(tmp_path, n=20)
    return tmp_path


def _base_cfg(raw_dir: Path, processed_dir: Path) -> dict:
    return {
        "data": {
            "raw_dir":                    str(raw_dir),
            "images_subdir":              "images",
            "annotations_txt_subdir":     "annotation_txt",
            "annotations_pdf_subdir":     "annotation_PDF",
            "processed_dir":              str(processed_dir),
            "splits":                     {"train": 0.8, "val": 0.1, "test": 0.1},
            "seed":                       42,
            "image_extensions":           [".png", ".jpg", ".jpeg", ".tif", ".tiff"],
            "annotation_source":          "txt",
        }
    }


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_collect_pairs(tmp_dataset, tmp_path):
    cfg = _base_cfg(tmp_dataset, tmp_path / "processed")
    builder = DatasetBuilder(cfg)
    builder.build()

    splits = builder.load()
    total = sum(len(v) for v in splits.values())
    assert total == 20, f"Expected 20 pairs, got {total}"


def test_split_ratios(tmp_dataset, tmp_path):
    cfg = _base_cfg(tmp_dataset, tmp_path / "processed")
    builder = DatasetBuilder(cfg)
    builder.build()

    splits = builder.load()
    assert len(splits["train"]) == 16   # 80% of 20
    assert len(splits["val"])   == 2    # 10%
    assert len(splits["test"])  == 2    # 10%


def test_deterministic_split(tmp_dataset, tmp_path):
    cfg = _base_cfg(tmp_dataset, tmp_path / "processed")
    builder = DatasetBuilder(cfg)
    builder.build()
    splits_a = builder.load()

    # Rebuild with force and compare
    builder.build(force=True)
    splits_b = builder.load()

    for split_name in ("train", "val", "test"):
        imgs_a = [s["image_path"] for s in splits_a[split_name]]
        imgs_b = [s["image_path"] for s in splits_b[split_name]]
        assert imgs_a == imgs_b, f"Split '{split_name}' is not deterministic!"


def test_no_rebuild_without_force(tmp_dataset, tmp_path):
    cfg = _base_cfg(tmp_dataset, tmp_path / "processed")
    builder = DatasetBuilder(cfg)
    builder.build()

    manifest = tmp_path / "processed" / "manifest.json"
    mtime_before = manifest.stat().st_mtime

    builder.build()  # should be a no-op
    mtime_after = manifest.stat().st_mtime
    assert mtime_before == mtime_after


def test_each_sample_has_required_keys(tmp_dataset, tmp_path):
    cfg = _base_cfg(tmp_dataset, tmp_path / "processed")
    builder = DatasetBuilder(cfg)
    builder.build()

    for split_name, items in builder.load().items():
        for item in items:
            for key in ("image_path", "annotation_path", "text", "stem"):
                assert key in item, f"Missing key '{key}' in {split_name} sample"
            assert item["text"], f"Empty text in {split_name} sample"