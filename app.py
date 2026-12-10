import cv2
import numpy as np
import streamlit as st

from PIL import Image, ImageOps
from src.face_extractor import FaceExtractor
from src.models.vit_detector import ViTDeepfakeDetector

st.set_page_config(page_title="Deepfake Face Analyzer", layout="wide")

@st.cache_resource(show_spinner="Loading face detector...")
def load_extractor() -> FaceExtractor:
    return FaceExtractor(max_faces=10)

@st.cache_resource(show_spinner="Loading ViT deepfake detector...")
def load_detector() -> ViTDeepfakeDetector:
    return ViTDeepfakeDetector()

st.title("Deepfake Face Analyzer (Image MVP)")
st.caption("MediaPipe Full-Range Face Extraction (1:1 +30% Margin) -> Vision Transformer")

st.sidebar.header("Detection Settings")
threshold = st.sidebar.slider(
    "Fake Decision Threshold",
    min_value=0.10, max_value=0.90, value=0.50, step=0.05,
    help="Higher = fewer false alarms on grainy/compressed photos; lower = catches subtler fakes.",
)
max_faces = st.sidebar.slider("Max Faces to Analyze", min_value=1, max_value=10, value=8, step=1)

uploaded_file = st.file_uploader("Upload a portrait or group image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    pil_img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    rgb_img = np.array(pil_img, dtype=np.uint8)
    extractor = load_extractor()
    detector = load_detector()

    with st.spinner("Detecting faces and analyzing..."):
        faces = extractor.extract_from_rgb(rgb_img)[:max_faces]
        if not faces:
            st.image(rgb_img, width="stretch")
            st.warning("No human face detected (minimum size: 40px). Please upload a clearer face photo.")
            st.stop()
        preds = detector.predict_batch([f.crop_rgb for f in faces], threshold=threshold)

    max_fake = max(p.fake_prob for p in preds)
    flagged = sum(1 for p in preds if p.fake_prob >= threshold)
    if max_fake >= threshold:
        st.error(f"SUSPICIOUS / LIKELY DEEPFAKE — {flagged}/{len(faces)} face(s) >= {threshold:.0%} threshold (Peak Fake: {max_fake:.1%})")
    else:
        st.success(f"LIKELY REAL — 0/{len(faces)} face(s) >= {threshold:.0%} threshold (Peak Fake: {max_fake:.1%})")
    annotated = rgb_img.copy()
    thickness = max(2, int(min(annotated.shape[:2]) / 250))
    font_scale = max(0.55, min(annotated.shape[:2]) / 900.0)
    for i, (face, pred) in enumerate(zip(faces, preds)):
        x1, y1, x2, y2 = face.bbox
        is_fake = pred.fake_prob >= threshold
        color = (220, 38, 38) if is_fake else (22, 163, 74)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        tag = f"#{i + 1}: {'FAKE' if is_fake else 'REAL'} ({pred.fake_prob:.0%})"
        cv2.putText(
            annotated, tag, (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA
        )
    left_col, right_col = st.columns([1.6, 1.0])
    with left_col:
        st.image(annotated, caption="Annotated Detections", width="stretch")
    with right_col:
        st.subheader("Scan Summary")
        st.metric("Faces Analyzed", len(faces))
        st.metric("Peak Fake Probability", f"{max_fake:.1%}")
        st.caption(f"Compute device: `{detector.device}`")
    st.subheader("Per-Face Breakdown (224x224 Model Inputs)")
    cols = st.columns(min(len(faces), 4))
    for i, (face, pred) in enumerate(zip(faces, preds)):
        with cols[i % 4]:
            st.image(face.crop_rgb, caption=f"Face #{i + 1} (det {face.confidence:.2f})", width="stretch")
            st.progress(pred.fake_prob, text=f"Fake: {pred.fake_prob:.1%} | Real: {pred.real_prob:.1%}")
            if pred.fake_prob >= threshold:
                st.error("FAKE")
            else:
                st.success("REAL")
    