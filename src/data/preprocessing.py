"""src/data/preprocessing.py

Image preprocessing and augmentation helpers used by dataset loaders.
All transforms are stateless callables so they can be composed freely.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

from PIL import Image, ImageEnhance, ImageFilter


# ── Basic loaders ─────────────────────────────────────────────────────────────

def load_image(path: str | Path, mode: str = "RGB") -> Image.Image:
    """Load an image from disk, converting to the requested mode."""
    return Image.open(path).convert(mode)


# ── Individual augmentation ops ───────────────────────────────────────────────

def random_rotation(img: Image.Image, max_degrees: float = 2.0) -> Image.Image:
    """Slight random rotation to simulate document skew."""
    angle = random.uniform(-max_degrees, max_degrees)
    return img.rotate(angle, expand=False, fillcolor=(255, 255, 255))


def random_brightness(img: Image.Image, factor_range: tuple = (0.8, 1.2)) -> Image.Image:
    lo, hi = factor_range
    factor = random.uniform(lo, hi)
    return ImageEnhance.Brightness(img).enhance(factor)


def random_contrast(img: Image.Image, factor_range: tuple = (0.8, 1.2)) -> Image.Image:
    lo, hi = factor_range
    factor = random.uniform(lo, hi)
    return ImageEnhance.Contrast(img).enhance(factor)


def random_jpeg_compression(img: Image.Image, quality_range: tuple = (50, 95)) -> Image.Image:
    """Simulate scan JPEG artefacts by re-encoding at random quality."""
    import io
    quality = random.randint(*quality_range)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def random_gaussian_noise(img: Image.Image, std: float = 5.0) -> Image.Image:
    """Add slight Gaussian noise (simulates scanner grain)."""
    import numpy as np
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, std, arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ── Composed pipelines ────────────────────────────────────────────────────────

def build_augmentation_pipeline(aug_cfg: dict) -> Callable[[Image.Image], Image.Image]:
    """
    Build a callable augmentation pipeline from the augmentation section of a
    YAML config dict.

    Expected keys (all optional, with defaults):
        enabled                  : bool   = True
        random_rotation_degrees  : float  = 2.0
        random_brightness        : float  = 0.2   (±delta)
        random_contrast          : float  = 0.2   (±delta)
        jpeg_compression_prob    : float  = 0.3
        gaussian_noise_prob      : float  = 0.2
        gaussian_noise_std       : float  = 5.0
    """
    if not aug_cfg.get("enabled", True):
        return lambda img: img   # identity – no augmentation

    rot_deg = aug_cfg.get("random_rotation_degrees", 2.0)
    bright_delta = aug_cfg.get("random_brightness", 0.2)
    contrast_delta = aug_cfg.get("random_contrast", 0.2)
    jpeg_prob = aug_cfg.get("jpeg_compression_prob", 0.3)
    noise_prob = aug_cfg.get("gaussian_noise_prob", 0.2)
    noise_std  = aug_cfg.get("gaussian_noise_std", 5.0)

    def pipeline(img: Image.Image) -> Image.Image:
        img = random_rotation(img, rot_deg)
        if bright_delta > 0:
            img = random_brightness(img, (1 - bright_delta, 1 + bright_delta))
        if contrast_delta > 0:
            img = random_contrast(img, (1 - contrast_delta, 1 + contrast_delta))
        if random.random() < jpeg_prob:
            img = random_jpeg_compression(img)
        if random.random() < noise_prob:
            img = random_gaussian_noise(img, noise_std)
        return img

    return pipeline


def build_eval_pipeline() -> Callable[[Image.Image], Image.Image]:
    """No-op pipeline used during validation / test (no augmentation)."""
    return lambda img: img