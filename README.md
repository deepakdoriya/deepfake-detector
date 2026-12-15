# Deepfake Forensics Analyzer

End-to-end **image and video deepfake detection** built around **MediaPipe BlazeFace** face extraction, a calibrated **ConvNeXt-Tiny + ViT-Small** ensemble, **Grad-CAM** visual saliency heatmaps, and a multi-tab **Streamlit** web app.

Designed to stay accurate on real-world photos and compressed social-media clips without flagging genuine blurry or low-light selfies as fake.

---

## Architecture & Key Features

```text
Image / Sampled Video Frames
   │
   ▼
MediaPipe FaceExtractor (BlazeFace Full-Range + Padded Fallback)
   ├──► Clamped 1:1 face crops (224×224 RGB) + optional wide portrait margin (0.60)
   │
   ▼
Dual-Backbone Ensemble (65% ConvNeXt-Tiny + 35% ViT-Small)
   ├──► Calibrated per-face probabilities + Youden's-J decision threshold
   ├──► Video temporal pooling (Top-K Mean / Mean / Max) + score timeline
   │
   ▼
Grad-CAM Visual Attribution (CNN & ViT saliency overlays)
```

- **Artifact-Free Face Cropping (`src/face_extractor.py`):** Extracts square `224×224` face crops clamped strictly inside frame boundaries (avoiding border-replication artifacts that skew high-frequency detectors) with a `+35%` neutral-padded full-range fallback for tight close-ups and an optional `margin=0.60` mode for hairline/background cues.
- **Complementary CNN + Transformer Ensemble:** Combines local convolutional texture cues (`convnext_tiny.in12k_ft_in1k`) with global patch-attention features (`vit_small_patch16_224.augreg_in21k_ft_in1k`), each trained with backbone-specific normalization, JPEG/blur/downscale degradations, and validation-calibrated thresholds.
- **Multi-Tab Forensics UI (`app.py`):**
  - **Image Analysis:** Multi-face bounding boxes, per-face confidence breakdown (`CNN` vs `ViT`), and Grad-CAM heatmaps.
  - **Video Analysis:** Frame sampling (`0.5–3.0 fps`), temporal probability timeline chart, `Top-K Mean` / `Mean` / `Max` pooling, and top suspicious frame inspection.
  - **Model Benchmarks:** Displays training curves, dataset sanity audit, and full evaluation tables (`reports/`).
- **Cloud-Ready Model Loading:** Loads local `weights/*.pt` files automatically when present, or fetches them on demand from HuggingFace Hub via `HF_CNN_REPO_ID` and `HF_VIT_REPO_ID`.

---

## Datasets & Training Methodology

All splits are strictly **identity- / clip-disjoint** (`0` leaked identities across `train` / `val` / `test`, verified by [dataset_v2_sanity_audit.md](reports/dataset_v2_sanity_audit.md)):

| Source | Role in Pipeline | Details |
|---|---|---|
| **FaceForensics++ (`c23`)** | Training / Val / Test | Balanced `1:1` identity sampling (`15` `original` frames vs `3` frames across each of 5 face-manipulation methods); `DeepFakeDetection` held out purely as zero-shot OOD test due to actor-pair overlap |
| **StyleGAN-140k** | Training / Val / Test | `FFHQ` (real) vs `StyleGAN` (fake) portraits processed through `FaceExtractor` (`85%` at `margin=0.30`, `15%` at `margin=0.60`) |
| **WildDeepfake** | Training / Val / Test | Real-world internet deepfake & authentic video clips (uncompressed tar clips; clip-level splits) |
| **OpenFake (`core`)** | Training / Val / Test | Photorealistic AI-generated vs authentic portraits filtered against watermarked/non-photorealistic subsets and normalized `<=1024px` |
| **Celeb-DF v2 (`518` test videos)** | **100% Blind Benchmark** | Never seen during training or threshold calibration |

Training uses domain-balanced `WeightedRandomSampler`, `0.05 / 0.95` label smoothing, JPEG (`Q=40–95`), Gaussian blur, random resized crops (`0.82–1.0`), downscale-upscale simulation (`64–160px -> 224px`), two-stage warmup + cosine fine-tuning, and Youden's-J threshold selection on the validation split.

---

## Benchmark Results

Full metrics are logged in [evaluation_report_v2.md](reports/evaluation_report_v2.md).

- **Validation Peak AUC:** `ConvNeXt-Tiny` = `0.9570` (`Acc = 0.9019`, `th = 0.510`) · `ViT-Small` = `0.9595` (`Acc = 0.9008`, `th = 0.600`)
- **Default Configuration:** `Ensemble (0.65 CNN + 0.35 ViT)` with `top_k_mean` video pooling (`~0.54` calibrated threshold)

### 1. Held-Out Test Splits & Cross-Dataset Evaluation

| Benchmark | Model / Pooling | Accuracy | ROC-AUC | F1 | Real Specificity | Fake Recall |
|---|---|---:|---:|---:|---:|---:|
| **Manifest v2 Overall** (`12,229` crops, cal) | Ensemble | 0.8127 | **0.9274** | 0.8304 | **0.9318** | — |
| **FaceForensics++ (`c23`)** (`4,500` crops, cal) | Ensemble | **0.9140** | **0.9728** | **0.9141** | **0.9129** | — |
| **StyleGAN-140k** (`2,998` crops, cal) | Ensemble | **0.9857** | **0.9994** | **0.9857** | **0.9840** | — |
| **WildDeepfake Crops** (`3,140` crops, cal) | Ensemble | 0.6774 | **0.8371** | 0.7308 | **0.8952** | — |
| **WildDeepfake Official Clips** (`157` clips, `0.50`) | ViT-Small / Ensemble | **0.7962** / 0.7580 | **0.9116** / 0.9104 | **0.8416** / 0.8061 | **0.9524** / **0.9524** | — |
| **OpenFake** (`1,591` crops, cal) | Ensemble / ViT | 0.4676 / 0.5317 | **0.7188** / 0.7074 | 0.6200 / 0.6820 | 0.8548 / 0.7581 | — |
| **Blind `Celeb-DF v2`** (`518` videos, `top_k_mean` cal) | Ensemble | **0.8205** | **0.8895** | **0.8626** | 0.7472 | **0.8588** |
| **Blind `Celeb-DF v2`** (`518` videos, `mean` cal) | Ensemble | 0.6931 | 0.8873 | 0.7061 | **0.9438** | 0.5618 |

> **Calibration Improvement vs. Initial Single-Backbone Baseline:** On blind `Celeb-DF v2` (`mean` pooling), the initial `ConvNeXt-Tiny` baseline suffered from `29.2%` Real Specificity (`0.8609` ROC-AUC), and blending the off-the-shelf HuggingFace ViT dropped AUC to `0.8169`. Balanced multi-domain calibration lifted `mean` Real Specificity to **`94.38%`** (`0.8873` ROC-AUC) and `top_k_mean` to **`0.8895` ROC-AUC / `82.05%` Accuracy**.

### 2. Compression Stress Test (`1,000` Test Crops, Ensemble)

| Quality | Accuracy | ROC-AUC | F1 |
|---|---:|---:|---:|
| Uncompressed (`raw_png`) | 0.8230 | **0.9356** | 0.8404 |
| Social Web (`jpeg_q85`) | 0.8210 | **0.9294** | 0.8409 |
| Heavy Compression (`jpeg_q65`) | 0.7950 | **0.9144** | 0.8158 |
| Aggressive (`jpeg_q45`) | 0.7890 | **0.9071** | 0.8070 |

### Known Out-of-Distribution Boundaries
- **Unseen Late-Generation AI Families (`OpenFake` Test Shard):** While `ViT-Small` / `Ensemble` generalize well to several generators (`wan-video-2.5` `89.47%` ViT, `seedream-v5.0` `76.47%` Ensemble, `midjourney-7` `66.02%` ViT), unseen test-only generator families absent from the training shards remain challenging (`flux.2-klein-9b`: `28.23%` Ensemble / `39.01%` ViT; `z-image-turbo`: `45.49%` / `52.30%`; `recraft-v3`: `6.67%` / `46.67%`).
- **Excluded Zero-Shot `FF++ DeepFakeDetection` (`n=100` videos):** Excluded from training to prevent 27-actor leakage; zero-shot recall is `0.4400` (CNN) / `0.3000` (ViT) / `0.3900` (Ensemble).

---

## Project Structure

```text
deepfake-detector/
├── app.py                              # Multi-tab Streamlit web application
├── pyproject.toml                      # Pytest configuration
├── requirements.txt                    # Runtime dependencies
├── reports/
│   ├── dataset_v2_sanity_audit.md      # Split leakage & resolution audit
│   ├── evaluation_report_v2.md         # Complete multi-benchmark evaluation
│   ├── evaluation_summary_v2.json      # Structured evaluation metrics
│   ├── cnn_v2_training_history.csv     # ConvNeXt-Tiny epoch metrics
│   └── vit_v2_training_history.csv     # ViT-Small epoch metrics
├── src/
│   ├── face_extractor.py               # MediaPipe face cropping & padded fallback
│   ├── models/
│   │   ├── cnn_detector.py             # ConvNeXt-Tiny inference & HF Hub loader
│   │   └── vit_detector.py             # timm ViT-Small inference & HF Hub loader
│   ├── explainability.py               # Grad-CAM overlays for CNN and ViT
│   ├── video_analyzer.py               # Unified image/video ensemble analyzer
│   ├── download_v2_data.py             # Streaming WildDeepfake & OpenFake downloader
│   ├── prepare_dataset.py              # Identity-safe splitting & manifest builder
│   ├── train_cnn.py                    # Two-stage calibrated trainer (ConvNeXt / ViT)
│   └── evaluate.py                     # Multi-benchmark & JPEG stress evaluator
├── tests/
│   └── test_pipeline.py                # Unit tests (face geometry, pooling, models, CAM)
└── weights/
    └── blaze_face_full_range.tflite    # MediaPipe face detector (1.03 MiB)
```

---

## Quickstart

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Get Model Checkpoints
Either place trained checkpoints locally under `weights/`:
- `weights/convnext_tiny_deepfake_v2.pt` (`106.20 MiB`)
- `weights/vit_small_deepfake_v2.pt` (`82.71 MiB`)

Or configure HuggingFace Hub environment variables / Streamlit secrets so `app.py` downloads them automatically on startup:
```toml
HF_CNN_REPO_ID = "<your-hf-username>/deepfake-detector-v2"
HF_VIT_REPO_ID = "<your-hf-username>/deepfake-detector-v2"
```

### 3. Run Tests & Launch App
```powershell
pytest -v
streamlit run app.py
```

---

## Reproducing Training & Benchmarks

```powershell
# 1. Extract local FaceForensics++ and StyleGAN-140k face crops
python -m src.prepare_dataset --skip-wild --skip-openfake

# 2. Stream & pre-normalize WildDeepfake and OpenFake subsets
python -m src.download_v2_data

# 3. Merge unified manifest_v2.csv and run leakage/quality audit
python -m src.prepare_dataset

# 4. Train ConvNeXt-Tiny and ViT-Small backbones
python -m src.train_cnn
python -m src.train_cnn --model-name vit_small_patch16_224.augreg_in21k_ft_in1k --checkpoint-out weights/vit_small_deepfake_v2.pt --history-out reports/vit_v2_training_history.csv

# 5. Run full evaluation suite
python -m src.evaluate
```

## Deploying to Streamlit Community Cloud
1. Upload `convnext_tiny_deepfake_v2.pt` and `vit_small_deepfake_v2.pt` to the root of a public HuggingFace model repository.
2. Push this repository (`weights/blaze_face_full_range.tflite` is already tracked in Git).
3. Deploy `app.py` on Streamlit Community Cloud and set `HF_CNN_REPO_ID` and `HF_VIT_REPO_ID` under **App Settings → Secrets**.
