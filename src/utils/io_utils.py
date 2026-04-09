"""src/utils/io_utils.py
File loading helpers shared across the project.
"""
from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

log = get_logger(__name__)


# ─── YAML ─────────────────────────────────────────────────────────────────────

def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, merging a 'defaults' base file if present."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg: dict = yaml.safe_load(f) or {}

    # Merge base config if listed under 'defaults'
    defaults = cfg.pop("defaults", [])
    base_cfg: dict = {}
    for entry in defaults:
        base_name = entry if isinstance(entry, str) else list(entry.values())[0]
        base_path = path.parent / f"{base_name}.yaml"
        if base_path.exists():
            with open(base_path, encoding="utf-8") as bf:
                base_cfg = _deep_merge(base_cfg, yaml.safe_load(bf) or {})
        else:
            log.warning(f"Base config not found: {base_path}")

    return _deep_merge(base_cfg, cfg)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins)."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ─── Text ──────────────────────────────────────────────────────────────────────

def read_txt(path: str | Path) -> str:
    """Read a plain-text annotation file, stripping leading/trailing whitespace."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().strip()


# ─── PDF ──────────────────────────────────────────────────────────────────────

def read_pdf_text(path: str | Path) -> str:
    """Extract plain text from a PDF annotation using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required for PDF annotation extraction. Run: pip install pypdf")

    reader = PdfReader(str(path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text).strip()


def read_annotation(path: str | Path) -> str:
    """Auto-detect txt vs pdf and return the annotation text."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        return read_txt(path)
    elif path.suffix.lower() == ".pdf":
        return read_pdf_text(path)
    else:
        raise ValueError(f"Unsupported annotation format: {path.suffix}")