import ast
from pathlib import Path

import numpy as np
import pytest
import timm
import torch

from src.evaluate import compute_binary_metrics, load_celebdf_test_list
from src.explainability import _vit_reshape_transform, explain_cnn_crop
from src.face_extractor import FaceCrop, FaceExtractor, VideoExtractionResult
from src.models.cnn_detector import CNNDeepfakeDetector
from src.models.vit_detector import DeepfakePrediction
from src.video_analyzer import DeepfakeAnalyzer, pool_frame_scores


class _StubExtractor:
    def __init__(self, faces: list[FaceCrop] | None = None, video_faces: list[FaceCrop] | None = None) -> None:
        self._faces = faces or []
        self._video_faces = video_faces or []

    def extract_from_rgb(self, rgb_image: np.ndarray, frame_idx: int | None = None) -> list[FaceCrop]:
        return list(self._faces)

    def extract_from_video(self, video_path, **kwargs) -> VideoExtractionResult:
        return VideoExtractionResult(
            faces=list(self._video_faces),
            total_frames_sampled=len(self._video_faces),
            frames_with_faces=len({f.frame_idx for f in self._video_faces}),
            fps=25.0,
            duration_sec=5.0,
        )

    def close(self) -> None:
        pass


class _StubDetector:
    def __init__(self, fixed_probs: list[float]) -> None:
        self.fixed_probs = fixed_probs
        self.device = torch.device("cpu")

    def predict_batch(self, crops_rgb, batch_size: int = 16, threshold: float = 0.5) -> list[DeepfakePrediction]:
        out = []
        for idx, _ in enumerate(crops_rgb):
            fp = float(self.fixed_probs[idx % len(self.fixed_probs)])
            out.append(
                DeepfakePrediction(
                    fake_prob=fp,
                    real_prob=1.0 - fp,
                    predicted_label="Fake" if fp >= threshold else "Real",
                    confidence=max(fp, 1.0 - fp),
                )
            )
        return out


def test_pool_frame_scores() -> None:
    scores = [0.1, 0.2, 0.9, 0.8, 0.7]
    assert pool_frame_scores([], pooling="top_k_mean") == 0.0
    assert pool_frame_scores(scores, pooling="max") == pytest.approx(0.9)
    assert pool_frame_scores(scores, pooling="mean") == pytest.approx(0.54)
    assert pool_frame_scores(scores, pooling="top_k_mean") == pytest.approx((0.9 + 0.8 + 0.7) / 3)
    with pytest.raises(ValueError):
        pool_frame_scores(scores, pooling="median")  # type: ignore[arg-type]


def test_face_crop_geometry_with_real_extractor_if_weights_present() -> None:
    weights = Path("weights/blaze_face_full_range.tflite")
    if not weights.exists():
        pytest.skip("MediaPipe weights not present")
    extractor = FaceExtractor(model_path=weights)
    try:
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        res_center = extractor._crop_square_face(dummy, 100, 50, 200, 200)
        res_corner = extractor._crop_square_face(dummy, 0, 0, 100, 140)
        assert res_center is not None and res_corner is not None
        assert res_center[0].shape == (224, 224, 3)
        assert res_corner[0].shape == (224, 224, 3)
        assert res_corner[1][0] == 0 and res_corner[1][1] == 0
    finally:
        extractor.close()


def test_analyzer_ensemble_and_empty_handling() -> None:
    dummy_crop = np.zeros((224, 224, 3), dtype=np.uint8)
    face = FaceCrop(crop_rgb=dummy_crop, bbox=(10, 10, 100, 100), confidence=0.9)
    analyzer = DeepfakeAnalyzer(
        extractor=_StubExtractor(faces=[face]),
        cnn_detector=_StubDetector([0.8]),
        vit_detector=_StubDetector([0.2]),
        cnn_weight=0.65,
    )
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    res_ens = analyzer.analyze_image(img, model_mode="ensemble", threshold=0.5)
    assert res_ens.peak_fake_prob == pytest.approx(0.65 * 0.8 + 0.35 * 0.2)
    assert res_ens.predicted_label == "Fake"

    res_vit = analyzer.analyze_image(img, model_mode="vit", threshold=0.5)
    assert res_vit.peak_fake_prob == pytest.approx(0.2)
    assert res_vit.predicted_label == "Real"

    empty_analyzer = DeepfakeAnalyzer(extractor=_StubExtractor(faces=[]))
    res_empty = empty_analyzer.analyze_image(img)
    assert res_empty.predicted_label == "No Face Detected"
    assert res_empty.faces == []


def test_analyze_video_timeline_and_top_suspicious() -> None:
    crop = np.zeros((224, 224, 3), dtype=np.uint8)
    probs = [0.1, 0.9, 0.2, 0.8, 0.7]
    video_faces = [
        FaceCrop(crop_rgb=crop, bbox=(0, 0, 50, 50), confidence=0.9, frame_idx=i * 10, timestamp_sec=i * 0.5)
        for i in range(len(probs))
    ]
    analyzer = DeepfakeAnalyzer(
        extractor=_StubExtractor(video_faces=video_faces),
        cnn_detector=_StubDetector(probs),
        vit_detector=_StubDetector(probs),
    )
    res = analyzer.analyze_video("unused.mp4", model_mode="cnn", pooling="top_k_mean", top_n_suspicious=2)
    assert len(res.timeline) == 5
    assert [t.frame_idx for t in res.timeline] == [0, 10, 20, 30, 40]
    assert res.video_fake_prob == pytest.approx((0.9 + 0.8 + 0.7) / 3)
    assert [s.fake_prob for s in res.top_suspicious] == pytest.approx([0.9, 0.8])


def test_cnn_detector_and_gradcam_on_synthetic_checkpoint(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "dummy_convnext.pt"
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
    torch.save(
        {"model_name": "convnext_tiny", "model_state_dict": model.state_dict(), "val_auc": 0.95, "epoch": 1},
        ckpt_path,
    )

    detector = CNNDeepfakeDetector(checkpoint_path=ckpt_path, device="cpu")
    crops = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(2)]
    preds = detector.predict_batch(crops, batch_size=2)
    assert len(preds) == 2
    for p in preds:
        assert 0.0 <= p.fake_prob <= 1.0
        assert p.fake_prob + p.real_prob == pytest.approx(1.0)

    cam_res = explain_cnn_crop(crops[0], detector, target_is_fake=True)
    assert cam_res.overlay_rgb.shape == (224, 224, 3)
    assert cam_res.overlay_rgb.dtype == np.uint8
    assert cam_res.heatmap.shape == (224, 224)
    assert float(cam_res.heatmap.min()) >= 0.0 and float(cam_res.heatmap.max()) <= 1.0 + 1e-5


def test_celebdf_label_inversion_and_binary_metrics(tmp_path: Path) -> None:
    list_file = tmp_path / "List_of_testing_videos.txt"
    list_file.write_text(
        "1 YouTube-real/00001.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n",
        encoding="utf-8",
    )
    items = load_celebdf_test_list(tmp_path)
    assert items[0][1] == 0
    assert items[1][1] == 1

    metrics = compute_binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]), threshold=0.5)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["tp"] == 2 and metrics["tn"] == 2


def test_vit_reshape_and_deployment_files() -> None:
    fake_tokens = torch.randn(2, 197, 768)
    spatial = _vit_reshape_transform(fake_tokens)
    assert spatial.shape == (2, 768, 14, 14)

    app_src = Path("app.py").read_text(encoding="utf-8")
    ast.parse(app_src)
    req_txt = Path("requirements.txt").read_text(encoding="utf-8")
    assert "opencv-python-headless" in req_txt
    assert "grad-cam" in req_txt
