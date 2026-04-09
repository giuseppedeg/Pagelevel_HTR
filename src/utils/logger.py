"""src/utils/logger.py
Centralised logging setup for the HTR project.
Supports both console, file, TensorBoard and (optionally) W&B.
"""
import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(name: str, log_file: Optional[str | Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Return a logger that writes to stdout and optionally to a file."""
    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler (optional)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def setup_wandb(cfg: dict, model_name: str) -> None:
    """Initialise Weights & Biases if enabled in config."""
    if not cfg.get("logging", {}).get("use_wandb", False):
        return
    try:
        import wandb
        wandb.init(
            project=cfg.get("wandb_project", "htr_project"),
            name=model_name,
            config=cfg,
        )
    except ImportError:
        logging.getLogger(__name__).warning("wandb not installed – skipping W&B init.")