# HTR Project — Historical Document Transcription

Fine-tuning and benchmarking of multiple HTR models on handwritten historical documents - Notarials.  
No line segmentation required. All models operate at **page level**.

Documentation:
https://docs.google.com/document/d/1HdaghXxG_9cCzCgStT_qYyKi9cVz1pX-qEOr74Paceo/edit?usp=sharing

## Models

| ID | Model | Status |
|----|-------|--------|
| `trocr_donut` | TrOCR + Donut | ✅ Baseline |
| `florence2`   | Florence-2    | 🔜 Planned |
| `paligemma2`  | PaliGemma 2   | 🔜 Planned |
| `qwen2vl`     | Qwen2-VL      | 🔜 Planned |


We can test different models:

1. **TrOCR + Donut** (page-level fine-tuning) 
* Donut (Document Understanding Transformer) by Clova AI is specifically designed to work without OCR/segmentation — it reads the image end-to-end 
* Fine-tunable on HuggingFace with your image+transcription pairs directly 
* No line splitting needed at all 


2. **Florence-2** (Microsoft) 
* Strong vision-language model with an OCR mode (<OCR> task prompt) 
* Can process full document images and return transcriptions 
* Fine-tunable on HuggingFace with modest GPU resources, 835 samples is enough to meaningfully fine-tune it 

 
3. **PaliGemma 2** (Google) 
* Multimodal model with strong document understanding 
* Can be fine-tuned for transcription tasks at page level 
* Available on HuggingFace for fine-tuning 

 
4. **Qwen2-VL**  (Alibaba)
* Vision-language model, very strong on document tasks 
* Handles variable resolution images well
* Fine-tuning is possible with tools like LLaMA-Factory or ms-swift (a bit more complicated to implement)

 
5. **Transkribus** — P2PaLA layout engine 
* It is used in Transkribus. 
* The code is open
* Optimized for difficult layout analysis 
* It could be uset out of transckribus, but it’ll require some coding


---

## Data Layout

The dataset is stored in ``/data/113-1/users/gdegregorio/datasets/Notarial``

Place your raw data under `data/` following this structure:

```
data/
├── dataset/
|   ├── imgs/
|   ├── annotation_txt/
|   └── annotation_PDF/          ← fallback if .txt is missing
└── dataset_split
    ├── train/
    |   └── pairs.json
    ├── test/
    ├── val/
    └── manifest.json

```

**The filename stem must match between the image and its annotation.**

---

## Quickstart

### Step 1 — Build dataset splits
We can generate a different data split:

```bash
python scripts/build_dataset.py
```

This generates the ``dataset_split`` folder.


### Step 2 — Explore the data
we can take a look at the data with the notebook:
```bash
jupyter lab notebooks/01_data_exploration.ipynb
```

### Step 3 — Train the baseline
For now, it is available only the code to train `t
TrOCR` and `Donut`:

```bash
# Train both TrOCR and Donut
python scripts/train.py --config configs/trocr_donut.yaml

# Train only TrOCR
python scripts/train.py --config configs/trocr_donut.yaml --model trocr

# Train only Donut
python scripts/train.py --config configs/trocr_donut.yaml --model donut
```

Checkpoints are saved to `outputs/checkpoints/trocr_donut/trocr/best`
and `outputs/checkpoints/trocr_donut/donut/best`.

To change the paths, use the config file:
```
configs/base.yaml
```

### Step 4 — Evaluate

```bash
python scripts/evaluate.py \
    --config configs/trocr_donut.yaml \
    --model  trocr \
    --ckpt   outputs/checkpoints/trocr_donut/trocr/best
```

Results (per-sample CSV + metrics JSON) are written to `outputs/predictions/`
and `outputs/reports/`.

### Step 5 — Single-image inference

```bash
python scripts/predict.py \
    --config configs/trocr_donut.yaml \
    --model  trocr \
    --ckpt   outputs/checkpoints/trocr_donut/trocr/best \
    --image  data/images/subfolder_a/page_001.jpg
```

---

## Configuration

All hyperparameters live in `configs/`.  
`base.yaml` defines shared paths and metrics.  risoluzione dell
Model-specific files (e.g. `trocr_donut.yaml`) inherit from `base.yaml` and override values.

Key parameters to tune for your dataset:

| Parameter | Location | Description |
|-----------|----------|-------------|
| `training.epochs` | `trocr_donut.yaml` | Increase if model hasn't converged |
| `training.batch_size` | `trocr_donut.yaml` | Reduce if OOM; compensate with `gradient_accumulation_steps` |
| `model.trocr.max_new_tokens` | `trocr_donut.yaml` | Set to ~1.2× your longest page transcription |
| `model.donut.image_size` | `trocr_donut.yaml` | Taller = better for portrait documents |
| `augmentation.random_rotation_degrees` | `trocr_donut.yaml` | Increase for badly skewed scans |

---

## Metrics

| Metric | Description |
|--------|-------------|
| **CER** | Character Error Rate — fraction of characters wrong (lower = better) |
| **WER** | Word Error Rate — fraction of words wrong (lower = better) |

Both are computed case-insensitively after stripping punctuation.

## ⚠️⚠️⚠️ Problems
I trained the models on the office machine: CVC175 - RTX 2080 Ti 12GB.

With this machine, I can't push the image resolution and training.

The results, therefore, are generally unsatisfactory.
You can find them in the documentation document https://docs.google.com/document/d/1HdaghXxG_9cCzCgStT_qYyKi9cVz1pX-qEOr74Paceo/edit?usp=sharing
in the "troct + Donut" tab

There are some bugs in the model that are preventing me from training on the cluster yet. There are some issues with the library versions that I need to resolve for more concrete results.
Although preliminary experiments don't look very promising.