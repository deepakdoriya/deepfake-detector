# Deepfake Forensics Analyzer (Image & Video)

End-to-end deepfake detection system for **images and videos** using MediaPipe Full-Range face extraction, a two-stage fine-tuned **ConvNeXt-Tiny** classifier (`FF++ C23` + `StyleGAN-140k`), a pretrained **HuggingFace ViT** comparison baseline, **Grad-CAM** visual attribution, and a multi-tab **Streamlit** web interface.

---

## Key Features
- **Robust Face Extraction (`src/face_extractor.py`)**: MediaPipe BlazeFace Full-Range detector (`RunningMode.IMAGE`), square crops with `+30%` margin (`BORDER_REPLICATE`), and duration-clamped stratified video sampling (`2 fps`, `16–40` frames capped at `120s`).
- **Actor-Leakage-Free Dataset & Training (`src/prepare_dataset.py`, `src/train_cnn.py`)**:
  - Group-level `70/15/15` split by actor/target ID on FaceForensics++ C23 (`55,982` crops across 6 forgery methods + `original`) combined with StyleGAN-140k (`28,000` crops across `FFHQ` + `StyleGAN`).
  - Domain-balanced `WeightedRandomSampler` (`66%` FF++ / `34%` StyleGAN) + forensic augmentations (`RandomHorizontalFlip`, `JPEG` quality `55–95`, `GaussianBlur`, `ColorJitter`).
  - Two-stage `convnext_tiny` training (`1` epoch frozen-backbone warmup @ `1e-3`, `6` epochs full Cosine fine-tuning @ `1e-4`), peaking at **`0.9953` Val ROC-AUC** (`Epoch 6`).
- **Unified Analyzer & Temporal Pooling (`src/video_analyzer.py`)**: Scores images and videos with `CNN`, `ViT`, or weighted `Ensemble`, supporting `mean`, `top_k_mean`, and `max` frame pooling plus per-second timelines.
- **Visual Explainability (`src/explainability.py`)**: Grad-CAM overlays (`pytorch-grad-cam`) for both `ConvNeXt-Tiny` (`stages[-1].blocks[-1]`) and HuggingFace `ViT` (`layernorm_before` + `[CLS]` token reshape).
- **Multi-Tab Streamlit UI (`app.py`)**: Image forensics, Video playback + timeline + suspicious frames, Grad-CAM heatmaps, and live evaluation benchmarks.

---

## Verified Benchmark Results (`src/evaluate.py`)

### 1. Held-Out Manifest Test Split (`12,392` Crops)
| Subset | Model | Samples | Accuracy | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|
| Overall Test | Fine-Tuned `ConvNeXt-Tiny` | 12,392 | **0.9779** | **0.9957** | **0.9852** |
| Overall Test | Pretrained `ViT-v2` (Baseline) | 12,392 | 0.4388 | 0.4564 | 0.5195 |
| Source: `ff_c23` | Fine-Tuned `ConvNeXt-Tiny` | 8,392 | 0.9691 | 0.9884 | 0.9821 |
| Source: `stylegan_140k` | Fine-Tuned `ConvNeXt-Tiny` | 4,000 | 0.9962 | 0.9997 | 0.9962 |

### 2. Unseen Cross-Dataset Generalization: Celeb-DF v2 (`518/518` Videos)
| Pooling | Model | Accuracy | ROC-AUC | F1 | Recall |
|---|---|---:|---:|---:|---:|
| `mean` | Fine-Tuned `ConvNeXt-Tiny` | 0.7452 | **0.8609** | 0.8350 | 0.9824 |
| `mean` | `Ensemble (0.65 CNN + 0.35 ViT)` | **0.7722** | 0.8169 | **0.8472** | 0.9618 |
| `top_k_mean` | Fine-Tuned `ConvNeXt-Tiny` | 0.6834 | 0.8394 | 0.8057 | 1.0000 |
| `max` | Fine-Tuned `ConvNeXt-Tiny` | 0.6680 | 0.6999 | 0.7981 | 1.0000 |

### 3. JPEG Compression Stress Test (`999` Stratified Test Crops)
| Compression | CNN Accuracy | CNN ROC-AUC | CNN F1 |
|---|---:|---:|---:|
| `raw_png` | 0.9760 | 0.9974 | 0.9839 |
| `jpeg_q85` | 0.9730 | 0.9934 | 0.9819 |
| `jpeg_q65` | 0.9610 | 0.9898 | 0.9738 |
| `jpeg_q45` | 0.9399 | 0.9834 | 0.9596 |

*(Full per-method tables and training logs live in [reports/evaluation_report.md](reports/evaluation_report.md) and [reports/cnn_training_history.csv](reports/cnn_training_history.csv).)*

---

## Project Structure
```text
deepfake-detector/
├── app.py                        # Streamlit web application (Image, Video, Benchmarks)
├── requirements.txt              # Deployment dependencies (opencv-python-headless)
├── .streamlit/config.toml        # Upload limits & headless server settings
├── src/
│   ├── face_extractor.py         # MediaPipe face cropping & clamped video sampling
│   ├── prepare_dataset.py        # Group-split FF++ & StyleGAN manifest builder
│   ├── train_cnn.py              # Two-stage ConvNeXt-Tiny training pipeline
│   ├── video_analyzer.py         # Unified image/video scoring & temporal pooling
│   ├── explainability.py         # Grad-CAM overlays for ConvNeXt & HF ViT
│   ├── evaluate.py               # Held-out, Celeb-DF v2, & JPEG stress benchmarks
│   └── models/
│       ├── cnn_detector.py       # ConvNeXt inference wrapper (+ optional HF Hub fallback)
│       └── vit_detector.py       # HuggingFace ViT baseline wrapper
└── tests/
    └── test_pipeline.py          # Pytest unit & smoke suite
```

---

## Quickstart
```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run unit tests
pytest -v

# 3. Launch Streamlit web app
streamlit run app.py
```

### Cloud Deployment Notes
- `weights/convnext_tiny_deepfake.pt` (~106.2 MB) exceeds GitHub's 100 MB limit and is excluded by `.gitignore`.
- To deploy on Streamlit Community Cloud, upload `weights/convnext_tiny_deepfake.pt` to a HuggingFace model repo and set `HF_CNN_REPO_ID="your-username/your-repo"` in Streamlit Secrets / environment variables.
