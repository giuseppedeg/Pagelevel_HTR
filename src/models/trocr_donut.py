"""src/models/trocr_donut.py

Baseline HTR model: TrOCR  +  Donut (page-level, no line segmentation).

Both sub-models share the same BaseHTRModel interface.
The top-level TrOCRDonutBaseline trains / evaluates both and reports
combined metrics so you get two baselines for the price of one run.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
    DonutProcessor,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    get_linear_schedule_with_warmup,
)

# Patch: prevent accelerate from deferring weight init to the meta device.
# Must be done before any model is loaded. Safe to call even if accelerate
# is not installed (the import is guarded).
def _disable_accelerate_meta_device() -> None:
    try:
        import accelerate.big_modeling as _bm
        # Override the context manager that puts models on meta device
        import contextlib
        _bm.init_empty_weights = contextlib.contextmanager(lambda: (yield))
        log_tmp = __import__("logging").getLogger(__name__)
        log_tmp.info("accelerate meta-device hook disabled.")
    except (ImportError, AttributeError):
        pass  # accelerate not installed or already patched


# Call immediately on import
_disable_accelerate_meta_device()

from src.data.dataset_loaders import (
    DONUT_TASK_END_TOKEN,
    DONUT_TASK_START_TOKEN,
    DonutDataset,
    TrOCRDataset,
)
from src.data.preprocessing import build_augmentation_pipeline, build_eval_pipeline, load_image
from src.evaluation.metrics import compute_cer_wer
from src.models.model import BaseHTRModel
from src.utils.logger import get_logger

log = get_logger(__name__, log_file=f"logs/training_trocrdonut.log")



def _get_linear_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup then linear decay scheduler (thin wrapper for readability)."""
    return get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )


def _setup_tensorboard_env(cfg: dict) -> None:
    """
    Set the TENSORBOARD_LOGGING_DIR environment variable that replaces the
    deprecated `logging_dir` argument in transformers >= 5.2.
    Only applied when use_tensorboard is true in config.
    """
    if cfg.get("logging", {}).get("use_tensorboard", False):
        log_dir = cfg.get("logging", {}).get("log_dir", "outputs/logs")
        os.environ.setdefault("TENSORBOARD_LOGGING_DIR", log_dir)
        log.info(f"TensorBoard log dir set to: {log_dir}")


def _assert_no_meta_tensors(model: torch.nn.Module, tag: str = "") -> None:
    """
    Raise a clear error if any parameter is still on the meta device.

    The meta device is a virtual device used by accelerate for deferred
    weight initialisation.  If any tensor is left on it when the HF Trainer
    tries to move the model to cuda:0 you get:
        RuntimeError: Tensor on device meta is not on the expected device cuda:0
    Calling this right after from_pretrained() surfaces the problem early with
    a helpful message instead of a cryptic crash inside the Trainer.
    """
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(
            f"{tag} {len(meta_params)} parameter(s) are still on the meta device "
            f"after loading — device_map=None did not take effect.\n"
            f"First affected: {meta_params[:5]}\n"
            f"Try: pip install --upgrade accelerate transformers"
        )
    log.info(f"{tag} All parameters materialised (no meta tensors). ✓")


# ══════════════════════════════════════════════════════════════════════════════
# TrOCR
# ══════════════════════════════════════════════════════════════════════════════

class TrOCRModel(BaseHTRModel):
    """
    Fine-tunes microsoft/trocr-large-printed (or -handwritten) on page images.
    Uses a VisionEncoderDecoder (ViT encoder + RoBERTa decoder).
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        model_cfg   = cfg["model"]["trocr"]
        self.checkpoint    = model_cfg["checkpoint"]
        self.max_new_tokens = model_cfg.get("max_new_tokens", 512)
        self.aug_cfg = cfg.get("augmentation", {})
        self.train_cfg = cfg["training"]

        self.processor: TrOCRProcessor | None = None
        self.model: VisionEncoderDecoderModel | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def _load_pretrained(self) -> None:
        _disable_accelerate_meta_device()
        log.info(f"[TrOCR] Loading pretrained checkpoint: {self.checkpoint}")
        self.processor = TrOCRProcessor.from_pretrained(self.checkpoint)

        # low_cpu_mem_usage=False prevents weights from being left on the
        # meta device, which causes "Tensor on device meta" errors with Trainer
        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.checkpoint,
            low_cpu_mem_usage=False,  # disable lazy weight init
            device_map=None,          # no accelerate auto-dispatch
        )
        _assert_no_meta_tensors(self.model, "[TrOCR]")
        self.model.to(self.device)

        # Gradient checkpointing: recomputes activations during backward
        # instead of storing them — cuts activation memory ~50% at the cost
        # of ~20% slower backward pass.  Controlled by config.
        if self.train_cfg.get("gradient_checkpointing", True):
            self.model.gradient_checkpointing_enable()
            log.info("[TrOCR] Gradient checkpointing enabled.")

        log.info(f"[TrOCR] Model loaded on {self.device}")

        # Required decoder config for generation
        self.model.config.decoder_start_token_id = self.processor.tokenizer.cls_token_id
        self.model.config.pad_token_id           = self.processor.tokenizer.pad_token_id
        self.model.config.eos_token_id           = self.processor.tokenizer.sep_token_id
        self.model.config.max_new_tokens         = self.max_new_tokens
        self.model.config.no_repeat_ngram_size   = 3
        self.model.config.early_stopping         = True
        self.model.config.num_beams              = 4

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        _disable_accelerate_meta_device()
        log.info(f"[TrOCR] Loading fine-tuned checkpoint from {checkpoint_path}")
        self.processor = TrOCRProcessor.from_pretrained(checkpoint_path)
        self.model     = VisionEncoderDecoderModel.from_pretrained(
            checkpoint_path, low_cpu_mem_usage=False, device_map=None,
        )
        _assert_no_meta_tensors(self.model, "[TrOCR]")
        self.model.to(self.device)

    # ── Training ───────────────────────────────────────────────────────────

    def train(
        self,
        train_samples: list[dict],
        val_samples: list[dict],
        output_dir: str | Path,
    ) -> None:
        self._load_pretrained()
        output_dir = Path(output_dir) / "trocr"
        output_dir.mkdir(parents=True, exist_ok=True)

        aug_fn  = build_augmentation_pipeline(self.aug_cfg)
        eval_fn = build_eval_pipeline()

        train_ds = TrOCRDataset(train_samples, self.processor,
                                max_target_length=self.max_new_tokens,
                                augment_fn=aug_fn)
        val_ds   = TrOCRDataset(val_samples,   self.processor,
                                max_target_length=self.max_new_tokens,
                                augment_fn=eval_fn)

        t       = self.train_cfg
        accum   = t.get("gradient_accumulation_steps", 4)
        use_fp16 = t.get("fp16", False) and torch.cuda.is_available()

        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=t["batch_size"],
            shuffle=True,
            num_workers=t.get("dataloader_num_workers", 2),
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=t["batch_size"],
            shuffle=False,
            num_workers=t.get("dataloader_num_workers", 2),
            pin_memory=torch.cuda.is_available(),
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=t["learning_rate"],
            weight_decay=t.get("weight_decay", 0.01),
        )

        total_steps  = len(train_loader) // accum * t["epochs"]
        warmup_steps = int(total_steps * t.get("warmup_ratio", 0.1))
        scheduler    = _get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler       = torch.cuda.amp.GradScaler(enabled=use_fp16)

        log.info(f"[TrOCR] warmup_steps={warmup_steps}  total_steps={total_steps}")
        log.info("[TrOCR] Starting training ...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log.info(f"[TrOCR] GPU memory before training: "
                     f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
                     f"{torch.cuda.memory_reserved() / 1e9:.2f} GB reserved")

        best_cer  = float("inf")
        best_path = output_dir / "best"

        for epoch in range(t["epochs"]):
            # Train
            self.model.train()
            optimizer.zero_grad()
            for i, batch in enumerate(tqdm(train_loader, desc=f"[TrOCR] Epoch {epoch+1}/{t['epochs']}")):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    outputs = self.model(**batch)
                    loss    = outputs.loss / accum
                scaler.scale(loss).backward()
                if (i + 1) % accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()

            # Validate
            preds, refs = [], []
            self.model.eval()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"[TrOCR] Val {epoch+1}"):
                    pixel_values = batch["pixel_values"].to(self.device)
                    generated    = self.model.generate(pixel_values)
                    decoded_preds  = self.processor.batch_decode(generated, skip_special_tokens=True)
                    label_ids      = batch["labels"].clone()
                    label_ids[label_ids == -100] = self.processor.tokenizer.pad_token_id
                    decoded_labels = self.processor.batch_decode(label_ids, skip_special_tokens=True)
                    preds.extend(decoded_preds)
                    refs.extend(decoded_labels)

            metrics = compute_cer_wer(preds, refs)
            log.info(f"[TrOCR] Epoch {epoch+1}: CER={metrics['cer']:.4f}  WER={metrics['wer']:.4f}")

            # Save checkpoint
            ckpt_path = output_dir / f"last"
            #ckpt_path = output_dir / f"epoch_{epoch+1}"
            self.model.save_pretrained(str(ckpt_path))
            self.processor.save_pretrained(str(ckpt_path))
            if metrics["cer"] < best_cer:
                best_cer = metrics["cer"]
                self.model.save_pretrained(str(best_path))
                self.processor.save_pretrained(str(best_path))
                log.info(f"[TrOCR] New best CER={best_cer:.4f} -> saved to {best_path}")

        log.info(f"[TrOCR] Training complete. Best CER={best_cer:.4f}")

    # ── Inference ──────────────────────────────────────────────────────────

    def predict(self, image_path: str | Path) -> str:
        assert self.model is not None, "Call load_checkpoint() or train() first."
        self.model.eval()
        img = load_image(image_path)
        pixel_values = self.processor(
            images=img, return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.no_grad():
            generated = self.model.generate(pixel_values)
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]

    def evaluate(self, test_samples: list[dict]) -> dict[str, float]:
        assert self.model is not None, "Call load_checkpoint() or train() first."
        self.model.to(self.device)
        self.model.eval()

        preds, refs = [], []
        for sample in tqdm(test_samples, desc="[TrOCR] Evaluating"):
            pred = self.predict(sample["image_path"])
            preds.append(pred)
            refs.append(sample["text"])

        metrics = compute_cer_wer(preds, refs)
        log.info(f"[TrOCR] Test metrics: {metrics}")
        return metrics

    # ── Helpers ────────────────────────────────────────────────────────────

    def _compute_metrics_fn(self):
        """Returns a compute_metrics callable for HF Trainer."""
        processor = self.processor

        def compute_metrics(pred):
            label_ids  = pred.label_ids
            pred_ids   = pred.predictions

            # Replace -100 (ignored padding) with pad token
            label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

            pred_str  = processor.batch_decode(pred_ids,   skip_special_tokens=True)
            label_str = processor.batch_decode(label_ids,  skip_special_tokens=True)

            return compute_cer_wer(pred_str, label_str)

        return compute_metrics

    def _report_to(self) -> list[str]:
        reporters = []
        log_cfg = self.cfg.get("logging", {})
        if log_cfg.get("use_wandb"):
            reporters.append("wandb")
        if log_cfg.get("use_tensorboard"):
            reporters.append("tensorboard")
        return reporters or ["none"]


# ══════════════════════════════════════════════════════════════════════════════
# Donut
# ══════════════════════════════════════════════════════════════════════════════

class DonutModel(BaseHTRModel):
    """
    Fine-tunes naver-clova-ix/donut-base for page-level HTR.
    No line segmentation needed — Donut reads the whole page image.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__(cfg)
        model_cfg = cfg["model"]["donut"]
        self.checkpoint    = model_cfg["checkpoint"]
        self.task_prompt   = model_cfg.get("task_prompt", DONUT_TASK_START_TOKEN)
        self.max_length    = model_cfg.get("max_length", 512)
        img_size           = model_cfg.get("image_size", [1280, 960])   # [H, W]
        self.image_size    = tuple(img_size)
        self.aug_cfg       = cfg.get("augmentation", {})
        self.train_cfg     = cfg["training"]

        self.processor: DonutProcessor | None = None
        self.model: VisionEncoderDecoderModel | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def _load_pretrained(self) -> None:
        _disable_accelerate_meta_device()
        log.info(f"[Donut] Loading pretrained checkpoint: {self.checkpoint}")
        self.processor = DonutProcessor.from_pretrained(self.checkpoint)

        # low_cpu_mem_usage=False prevents weights from being left on the
        # meta device, which causes "Tensor on device meta" errors with Trainer
        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.checkpoint,
            low_cpu_mem_usage=False,  # disable lazy weight init
            device_map=None,          # no accelerate auto-dispatch
        )
        _assert_no_meta_tensors(self.model, "[Donut]")
        self.model.to(self.device)

        if self.train_cfg.get("gradient_checkpointing", True):
            self.model.gradient_checkpointing_enable()
            log.info("[Donut] Gradient checkpointing enabled.")

        log.info(f"[Donut] Model loaded on {self.device}")

        # Register custom task tokens
        new_tokens = [DONUT_TASK_START_TOKEN, DONUT_TASK_END_TOKEN]
        num_added  = self.processor.tokenizer.add_tokens(new_tokens)
        if num_added > 0:
            self.model.decoder.resize_token_embeddings(len(self.processor.tokenizer))
            log.info(f"[Donut] Added {num_added} task tokens to tokenizer.")

        # Update processor image size
        self.processor.feature_extractor.size = {
            "height": self.image_size[0],
            "width":  self.image_size[1],
        }
        self.processor.feature_extractor.do_align_long_axis = False

        # Decoder config
        self.model.config.pad_token_id           = self.processor.tokenizer.pad_token_id
        self.model.config.decoder_start_token_id = self.processor.tokenizer.convert_tokens_to_ids(
            [DONUT_TASK_START_TOKEN]
        )[0]

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        _disable_accelerate_meta_device()
        log.info(f"[Donut] Loading fine-tuned checkpoint from {checkpoint_path}")
        self.processor = DonutProcessor.from_pretrained(checkpoint_path)
        self.model     = VisionEncoderDecoderModel.from_pretrained(
            checkpoint_path, low_cpu_mem_usage=False, device_map=None,
        )
        _assert_no_meta_tensors(self.model, "[Donut]")
        self.model.to(self.device)

    # ── Training ───────────────────────────────────────────────────────────

    def train(
        self,
        train_samples: list[dict],
        val_samples: list[dict],
        output_dir: str | Path,
    ) -> None:
        self._load_pretrained()
        output_dir = Path(output_dir) / "donut"
        output_dir.mkdir(parents=True, exist_ok=True)

        aug_fn  = build_augmentation_pipeline(self.aug_cfg)
        eval_fn = build_eval_pipeline()

        train_ds = DonutDataset(train_samples, self.processor, self.model,
                                max_length=self.max_length, augment_fn=aug_fn)
        val_ds   = DonutDataset(val_samples,   self.processor, self.model,
                                max_length=self.max_length, augment_fn=eval_fn)

        t       = self.train_cfg
        accum   = t.get("gradient_accumulation_steps", 8)
        use_fp16 = t.get("fp16", False) and torch.cuda.is_available()

        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=t["batch_size"],
            shuffle=True,
            num_workers=t.get("dataloader_num_workers", 2),
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=t["batch_size"],
            shuffle=False,
            num_workers=t.get("dataloader_num_workers", 2),
            pin_memory=torch.cuda.is_available(),
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=t["learning_rate"],
            weight_decay=t.get("weight_decay", 0.01),
        )

        total_steps  = len(train_loader) // accum * t["epochs"]
        warmup_steps = int(total_steps * t.get("warmup_ratio", 0.1))
        scheduler    = _get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler       = torch.cuda.amp.GradScaler(enabled=use_fp16)

        log.info(f"[Donut] warmup_steps={warmup_steps}  total_steps={total_steps}")
        log.info("[Donut] Starting training ...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log.info(f"[Donut] GPU memory before training: "
                     f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
                     f"{torch.cuda.memory_reserved() / 1e9:.2f} GB reserved")

        best_cer  = float("inf")
        best_path = output_dir / "best"

        for epoch in range(t["epochs"]):
            # Train
            self.model.train()
            optimizer.zero_grad()
            for i, batch in enumerate(tqdm(train_loader, desc=f"[Donut] Epoch {epoch+1}/{t['epochs']}")):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    outputs = self.model(**batch)
                    loss    = outputs.loss / accum
                scaler.scale(loss).backward()
                if (i + 1) % accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()

            # Validate
            preds, refs = [], []
            self.model.eval()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with torch.no_grad():
                # Build the decoder prompt (task start token) for generation.
                # This is constructed here rather than stored in the batch,
                # because it is only needed at inference time.
                task_token_id = self.processor.tokenizer.convert_tokens_to_ids(
                    [DONUT_TASK_START_TOKEN]
                )[0]
                for batch in tqdm(val_loader, desc=f"[Donut] Val {epoch+1}"):
                    pixel_values = batch["pixel_values"].to(self.device)
                    batch_size   = pixel_values.shape[0]
                    decoder_input_ids = torch.full(
                        (batch_size, 1), task_token_id, dtype=torch.long, device=self.device
                    )
                    generated = self.model.generate(
                        pixel_values,
                        decoder_input_ids=decoder_input_ids,
                        max_length=self.max_length,
                        pad_token_id=self.processor.tokenizer.pad_token_id,
                        eos_token_id=self.processor.tokenizer.eos_token_id,
                        use_cache=True,
                        num_beams=4,
                        bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                        return_dict_in_generate=True,
                    )
                    seqs = self.processor.batch_decode(generated.sequences)
                    def clean(s):
                        return (s.replace(DONUT_TASK_START_TOKEN, "")
                                 .replace(DONUT_TASK_END_TOKEN, "")
                                 .replace(self.processor.tokenizer.eos_token, "")
                                 .strip())
                    decoded_preds = [clean(s) for s in seqs]
                    label_ids     = batch["labels"].clone()
                    label_ids[label_ids == -100] = self.processor.tokenizer.pad_token_id
                    decoded_labels = self.processor.batch_decode(label_ids, skip_special_tokens=True)
                    decoded_labels = [clean(s) for s in decoded_labels]
                    preds.extend(decoded_preds)
                    refs.extend(decoded_labels)

            metrics = compute_cer_wer(preds, refs)
            log.info(f"[Donut] Epoch {epoch+1}: CER={metrics['cer']:.4f}  WER={metrics['wer']:.4f}")

            # Save checkpoint
            ckpt_path = output_dir / f"last"
            #ckpt_path = output_dir / f"epoch_{epoch+1}"
            self.model.save_pretrained(str(ckpt_path))
            self.processor.save_pretrained(str(ckpt_path))
            if metrics["cer"] < best_cer:
                best_cer = metrics["cer"]
                self.model.save_pretrained(str(best_path))
                self.processor.save_pretrained(str(best_path))
                log.info(f"[Donut] New best CER={best_cer:.4f} -> saved to {best_path}")

        log.info(f"[Donut] Training complete. Best CER={best_cer:.4f}")

    # ── Inference ──────────────────────────────────────────────────────────

    def predict(self, image_path: str | Path) -> str:
        assert self.model is not None, "Call load_checkpoint() or train() first."
        self.model.eval()
        img = load_image(image_path)
        pixel_values = self.processor(img, return_tensors="pt").pixel_values.to(self.device)

        decoder_input_ids = self.processor.tokenizer(
            self.task_prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

        with torch.no_grad():
            generated = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=self.max_length,
                early_stopping=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=4,
                bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )
        seq = self.processor.batch_decode(generated.sequences)[0]
        # Strip task tokens and eos
        seq = seq.replace(self.processor.tokenizer.eos_token, "").strip()
        seq = seq.replace(DONUT_TASK_START_TOKEN, "").replace(DONUT_TASK_END_TOKEN, "").strip()
        return seq

    def evaluate(self, test_samples: list[dict]) -> dict[str, float]:
        assert self.model is not None, "Call load_checkpoint() or train() first."
        self.model.to(self.device)
        self.model.eval()

        preds, refs = [], []
        for sample in tqdm(test_samples, desc="[Donut] Evaluating"):
            pred = self.predict(sample["image_path"])
            preds.append(pred)
            refs.append(sample["text"])

        metrics = compute_cer_wer(preds, refs)
        log.info(f"[Donut] Test metrics: {metrics}")
        return metrics

    # ── Helpers ────────────────────────────────────────────────────────────

    def _compute_metrics_fn(self):
        processor        = self.processor
        task_start_token = DONUT_TASK_START_TOKEN
        task_end_token   = DONUT_TASK_END_TOKEN

        def compute_metrics(pred):
            label_ids = pred.label_ids
            pred_ids  = pred.predictions
            label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

            pred_str  = processor.batch_decode(pred_ids,  skip_special_tokens=True)
            label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

            # Clean task tokens from predictions
            def clean(s):
                return (s.replace(task_start_token, "")
                          .replace(task_end_token, "")
                          .strip())

            pred_str  = [clean(s) for s in pred_str]
            label_str = [clean(s) for s in label_str]

            return compute_cer_wer(pred_str, label_str)

        return compute_metrics

    def _report_to(self) -> list[str]:
        reporters = []
        log_cfg = self.cfg.get("logging", {})
        if log_cfg.get("use_wandb"):
            reporters.append("wandb")
        if log_cfg.get("use_tensorboard"):
            reporters.append("tensorboard")
        return reporters or ["none"]


# ══════════════════════════════════════════════════════════════════════════════
# Combined baseline (trains both, reports both)
# ══════════════════════════════════════════════════════════════════════════════

class TrOCRDonutBaseline:
    """
    Convenience wrapper that trains and evaluates both TrOCR and Donut
    in a single call, returning combined metrics.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.trocr = TrOCRModel(cfg)
        self.donut = DonutModel(cfg)

    def train(
        self,
        train_samples: list[dict],
        val_samples: list[dict],
        output_dir: str | Path,
    ) -> None:
        model_cfg = self.cfg["model"]

        if model_cfg["trocr"].get("enabled", True):
            self.trocr.train(train_samples, val_samples, output_dir)
        else:
            log.info("[Baseline] TrOCR disabled in config, skipping.")

        if model_cfg["donut"].get("enabled", True):
            self.donut.train(train_samples, val_samples, output_dir)
        else:
            log.info("[Baseline] Donut disabled in config, skipping.")

    def evaluate(
        self,
        test_samples: list[dict],
        trocr_ckpt: str | Path | None = None,
        donut_ckpt: str | Path | None = None,
    ) -> dict[str, dict[str, float]]:
        results: dict[str, dict[str, float]] = {}

        if trocr_ckpt:
            self.trocr.load_checkpoint(trocr_ckpt)
        if self.trocr.model is not None:
            results["trocr"] = self.trocr.evaluate(test_samples)

        if donut_ckpt:
            self.donut.load_checkpoint(donut_ckpt)
        if self.donut.model is not None:
            results["donut"] = self.donut.evaluate(test_samples)

        return results