import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.explainability import explain_cnn_crop, explain_vit_crop
from src.face_extractor import FaceExtractor
from src.models.cnn_detector import CNNDeepfakeDetector
from src.models.vit_detector import ViTDeepfakeDetector
from src.video_analyzer import DeepfakeAnalyzer, ModelMode, PoolingMode

st.set_page_config(page_title="Deepfake Forensics Analyzer", page_icon=":material/policy:", layout="wide")


DEFAULT_HF_REPO = "Unknown1803/deepfake-detector"


def _get_secret_or_env(key: str, default: str | None = None) -> str | None:
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


@st.cache_resource(show_spinner="Loading face detector...")
def load_extractor() -> FaceExtractor:
    return FaceExtractor(max_faces=10)


@st.cache_resource(show_spinner="Loading fine-tuned ConvNeXt-Tiny detector...")
def load_cnn_detector() -> CNNDeepfakeDetector:
    return CNNDeepfakeDetector(
        hf_repo_id=_get_secret_or_env("HF_CNN_REPO_ID", DEFAULT_HF_REPO)
    )


@st.cache_resource(show_spinner="Loading fine-tuned ViT-Small detector...")
def load_vit_detector() -> ViTDeepfakeDetector:
    return ViTDeepfakeDetector(
        hf_repo_id=_get_secret_or_env("HF_VIT_REPO_ID", DEFAULT_HF_REPO)
    )


def build_analyzer(model_mode: ModelMode, cnn_weight: float) -> DeepfakeAnalyzer:
    extractor = load_extractor()
    cnn = load_cnn_detector() if model_mode in ("ensemble", "cnn") else None
    vit = load_vit_detector() if model_mode in ("ensemble", "vit") else None
    return DeepfakeAnalyzer(
        extractor=extractor,
        cnn_detector=cnn,
        vit_detector=vit,
        cnn_weight=cnn_weight,
    )


def _format_model_breakdown(cnn_prob: float | None, vit_prob: float | None) -> str:
    parts = []
    if cnn_prob is not None:
        parts.append(f"CNN {cnn_prob:.1%}")
    if vit_prob is not None:
        parts.append(f"ViT {vit_prob:.1%}")
    return " | ".join(parts)


def _render_gradcam(
    crop_rgb: np.ndarray, analyzer: DeepfakeAnalyzer, model_mode: ModelMode
) -> np.ndarray | None:
    if model_mode in ("ensemble", "cnn"):
        return explain_cnn_crop(crop_rgb, analyzer.get_cnn_detector(), target_is_fake=True).overlay_rgb
    return explain_vit_crop(crop_rgb, analyzer.get_vit_detector(), target_is_fake=True).overlay_rgb


st.title("Deepfake Forensics Analyzer")
st.caption(
    "MediaPipe Clamped Face Extraction -> Calibrated ConvNeXt-Tiny + ViT-Small + Grad-CAM"
)

st.sidebar.header("Model & Threshold")
MODEL_CHOICES: dict[str, ModelMode] = {
    "Ensemble (CNN + ViT-Small, Recommended)": "ensemble",
    "Fine-Tuned ConvNeXt-Tiny": "cnn",
    "Fine-Tuned ViT-Small": "vit",
}
selected_model_label = st.sidebar.selectbox("Detection Model", list(MODEL_CHOICES.keys()), index=0)
model_mode: ModelMode = MODEL_CHOICES[selected_model_label]

cnn_weight = 0.65
if model_mode == "ensemble":
    cnn_weight = st.sidebar.slider(
        "Ensemble CNN Weight",
        min_value=0.00,
        max_value=1.00,
        value=0.65,
        step=0.05,
        help="Blend weight between fine-tuned ConvNeXt-Tiny and ViT-Small.",
    )

analyzer = build_analyzer(model_mode, cnn_weight)
calibrated_default = min(0.90, max(0.10, analyzer.default_threshold_for(model_mode, cnn_weight)))
threshold = st.sidebar.slider(
    "Fake Decision Threshold",
    min_value=0.10,
    max_value=0.90,
    value=float(round(calibrated_default * 20) / 20),
    step=0.05,
    key=f"th_{model_mode}",
    help="Defaults to checkpoint validation-calibrated Youden's-J threshold.",
)

show_gradcam = st.sidebar.checkbox("Generate Grad-CAM Heatmaps", value=True)

st.sidebar.header("Image Options")
max_faces = st.sidebar.slider("Max Faces per Image", min_value=1, max_value=10, value=8, step=1)
wider_context = st.sidebar.checkbox(
    "Wider Portrait Context (margin=0.60)",
    value=False,
    help="Includes outer hair, ears, and background boundaries (matches v2 15% wide-margin training crops).",
)
active_margin = 0.60 if wider_context else None

st.sidebar.header("Video Options")
POOLING_CHOICES: dict[str, PoolingMode] = {
    "Top-K Mean (Recommended)": "top_k_mean",
    "Mean Across Frames": "mean",
    "Max Peak Frame": "max",
}
selected_pool_label = st.sidebar.selectbox("Temporal Pooling", list(POOLING_CHOICES.keys()), index=0)
pooling_mode: PoolingMode = POOLING_CHOICES[selected_pool_label]
sample_rate = st.sidebar.slider("Sample Rate (fps)", min_value=0.5, max_value=3.0, value=2.0, step=0.5)

tab_img, tab_vid, tab_bench = st.tabs(["Image Analysis", "Video Analysis", "Model Benchmarks"])

with tab_img:
    uploaded_img = st.file_uploader(
        "Upload a portrait or group image",
        type=["jpg", "jpeg", "png", "webp"],
        key="img_uploader",
    )
    if uploaded_img is not None:
        pil_img = ImageOps.exif_transpose(Image.open(uploaded_img)).convert("RGB")
        rgb_img = np.array(pil_img, dtype=np.uint8)

        with st.spinner("Detecting faces and analyzing..."):
            res = analyzer.analyze_image(
                rgb_img,
                model_mode=model_mode,
                threshold=threshold,
                max_faces=max_faces,
                cnn_weight=cnn_weight,
                margin=active_margin,
            )

        if not res.faces:
            st.image(rgb_img, width="stretch", alt="Uploaded image with no human face detected")
            st.warning("No human face detected (minimum size: 40px). Please upload a clearer face photo.")
        else:
            if res.predicted_label == "Fake":
                st.error(
                    f"SUSPICIOUS / LIKELY DEEPFAKE — {res.flagged_count}/{len(res.faces)} face(s) "
                    f">= {threshold:.0%} threshold (Peak Fake: {res.peak_fake_prob:.1%})"
                )
            else:
                st.success(
                    f"LIKELY REAL — 0/{len(res.faces)} face(s) >= {threshold:.0%} threshold "
                    f"(Peak Fake: {res.peak_fake_prob:.1%})"
                )

            annotated = rgb_img.copy()
            thickness = max(2, int(min(annotated.shape[:2]) / 250))
            font_scale = max(0.55, min(annotated.shape[:2]) / 900.0)
            for i, item in enumerate(res.faces):
                x1, y1, x2, y2 = item.face.bbox
                is_fake = item.fake_prob >= threshold
                color = (220, 38, 38) if is_fake else (22, 163, 74)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
                tag = f"#{i + 1}: {'FAKE' if is_fake else 'REAL'} ({item.fake_prob:.0%})"
                cv2.putText(
                    annotated,
                    tag,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color,
                    thickness,
                    cv2.LINE_AA,
                )

            left_col, right_col = st.columns([1.6, 1.0])
            with left_col:
                st.image(
                    annotated,
                    caption="Annotated Detections",
                    width="stretch",
                    alt="Uploaded image annotated with fake and real face bounding boxes",
                )
            with right_col:
                st.subheader("Scan Summary")
                st.metric("Faces Analyzed", len(res.faces))
                st.metric("Peak Fake Probability", f"{res.peak_fake_prob:.1%}")
                active_dev = (
                    analyzer.get_cnn_detector().device
                    if model_mode in ("ensemble", "cnn")
                    else analyzer.get_vit_detector().device
                )
                margin_lbl = "0.60 (wide)" if wider_context else "0.30 (standard)"
                st.caption(f"Mode: `{model_mode}` | Margin: `{margin_lbl}` | Device: `{active_dev}`")

            st.subheader("Per-Face Breakdown & Grad-CAM")
            cols = st.columns(min(len(res.faces), 4))
            for i, item in enumerate(res.faces):
                with cols[i % 4]:
                    st.image(
                        item.face.crop_rgb,
                        caption=f"Face #{i + 1} (det {item.face.confidence:.2f})",
                        width="stretch",
                        alt=f"Aligned 224x224 face crop number {i + 1}",
                    )
                    if show_gradcam:
                        cam_rgb = _render_gradcam(item.face.crop_rgb, analyzer, model_mode)
                        if cam_rgb is not None:
                            cam_lbl = "CNN Grad-CAM" if model_mode in ("ensemble", "cnn") else "ViT Grad-CAM"
                            st.image(
                                cam_rgb,
                                caption=cam_lbl,
                                width="stretch",
                                alt=f"{cam_lbl} saliency overlay for face {i + 1}",
                            )
                    st.progress(item.fake_prob, text=f"Fake: {item.fake_prob:.1%}")
                    breakdown = _format_model_breakdown(item.cnn_fake_prob, item.vit_fake_prob)
                    if breakdown:
                        st.caption(breakdown)
                    if item.fake_prob >= threshold:
                        st.error("FAKE")
                    else:
                        st.success("REAL")

with tab_vid:
    uploaded_vid = st.file_uploader(
        "Upload a video clip",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="vid_uploader",
    )
    if uploaded_vid is not None:
        suffix = Path(uploaded_vid.name).suffix or ".mp4"
        video_bytes = uploaded_vid.getvalue()
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(video_bytes)
                tmp_path = Path(tmp.name)

            with st.spinner("Sampling video frames and scoring faces..."):
                v_res = analyzer.analyze_video(
                    tmp_path,
                    model_mode=model_mode,
                    threshold=threshold,
                    pooling=pooling_mode,
                    rate=sample_rate,
                    cnn_weight=cnn_weight,
                )

            v_left, v_right = st.columns([1.4, 1.0])
            with v_left:
                st.video(video_bytes, alt="Uploaded video preview")
            with v_right:
                st.subheader("Video Verdict")
                if v_res.predicted_label == "No Face Detected":
                    st.warning("No human face detected in sampled video frames.")
                elif v_res.predicted_label == "Fake":
                    st.error(
                        f"SUSPICIOUS / LIKELY DEEPFAKE — {v_res.video_fake_prob:.1%} "
                        f"({pooling_mode}, threshold {threshold:.0%})"
                    )
                else:
                    st.success(
                        f"LIKELY REAL — {v_res.video_fake_prob:.1%} "
                        f"({pooling_mode}, threshold {threshold:.0%})"
                    )
                st.metric("Pooled Fake Score", f"{v_res.video_fake_prob:.1%}")
                st.metric(
                    "Frames With Faces",
                    f"{v_res.frames_with_faces} / {v_res.total_frames_sampled}",
                )
                st.caption(
                    f"Duration: {v_res.duration_sec:.1f}s @ {v_res.fps:.1f} fps | Mode: `{model_mode}`"
                )

            if v_res.timeline:
                st.subheader("Deepfake Score Timeline")
                tl_df = pd.DataFrame(
                    [
                        {
                            "Time (s)": round(fs.timestamp_sec, 2),
                            "Peak Fake Prob": round(fs.peak_fake_prob, 4),
                        }
                        for fs in v_res.timeline
                    ]
                ).set_index("Time (s)")
                st.line_chart(tl_df, alt="Deepfake probability timeline across sampled video timestamps")

            if v_res.top_suspicious:
                st.subheader("Top Suspicious Frame Crops")
                s_cols = st.columns(min(len(v_res.top_suspicious), 4))
                for idx, item in enumerate(v_res.top_suspicious):
                    with s_cols[idx % 4]:
                        ts = item.face.timestamp_sec or 0.0
                        st.image(
                            item.face.crop_rgb,
                            caption=f"t={ts:.2f}s (frame {item.face.frame_idx})",
                            width="stretch",
                            alt=f"Suspicious face crop at {ts:.2f} seconds",
                        )
                        if show_gradcam and idx < 2:
                            cam_rgb = _render_gradcam(item.face.crop_rgb, analyzer, model_mode)
                            if cam_rgb is not None:
                                cam_lbl = "CNN Grad-CAM" if model_mode in ("ensemble", "cnn") else "ViT Grad-CAM"
                                st.image(
                                    cam_rgb,
                                    caption=cam_lbl,
                                    width="stretch",
                                    alt=f"{cam_lbl} overlay for frame {item.face.frame_idx}",
                                )
                        st.progress(item.fake_prob, text=f"Fake: {item.fake_prob:.1%}")
                        breakdown = _format_model_breakdown(item.cnn_fake_prob, item.vit_fake_prob)
                        if breakdown:
                            st.caption(breakdown)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

with tab_bench:
    st.subheader("Dataset v2 Sanity Audit, Training History & Benchmarks")
    audit_path = Path("reports/dataset_v2_sanity_audit.md")
    if audit_path.exists():
        st.markdown(audit_path.read_text(encoding="utf-8"))

    for title, hist_file in [
        ("ConvNeXt-Tiny v2 Training Curve", Path("reports/cnn_v2_training_history.csv")),
        ("ViT-Small v2 Training Curve", Path("reports/vit_v2_training_history.csv")),
        ("ConvNeXt-Tiny v1 Baseline Curve", Path("reports/cnn_training_history.csv")),
    ]:
        if hist_file.exists():
            hist_df = pd.read_csv(hist_file)
            st.write(f"**{title}**")
            st.line_chart(
                hist_df.set_index("epoch")[["train_auc", "val_auc"]],
                alt=f"{title} training and validation ROC-AUC across epochs",
            )
            st.dataframe(hist_df, width="stretch", alt=f"{title} training metrics table")

    for rep in (Path("reports/evaluation_report_v2.md"), Path("reports/evaluation_report.md")):
        if rep.exists():
            st.markdown(rep.read_text(encoding="utf-8"))
            break
