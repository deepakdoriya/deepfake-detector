import ast
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.download_v2_data import is_photorealistic_openfake, prenormalize_openfake_image
from src.evaluate import compute_binary_metrics, load_celebdf_test_list
from src.explainability import _vit_reshape_transform, explain_cnn_crop, explain_vit_crop
from src.face_extractor import FaceCrop, FaceExtractor, VideoExtractionResult
from src.models.cnn_detector import CNNDeepfakeDetector
from src.models.vit_detector import DeepfakePrediction, ViTDeepfakeDetector
from src.prepare_dataset import deterministic_wide_margin, run_sanity_audit
from src.train_cnn import (
    RandomDownscaleUpscale,
    build_domain_sampler,
    compute_optimal_threshold,
    resolve_model_norm,
    run_one_epoch,
)
from src.video_analyzer import DeepfakeAnalyzer, pool_frame_scores


class _StubExtractor:
    def __init__(
        self,
        faces: list[FaceCrop] | None = None,
        video_faces: list[FaceCrop] | None = None,
    ) -> None:
        self._faces = faces or []
        self._video_faces = video_faces or []
        self.last_margin: float | None = None

    def extract_from_rgb(
        self,
        rgb_image: np.ndarray,
        frame_idx: int | None = None,
        margin: float | None = None,
    ) -> list[FaceCrop]:
        self.last_margin = margin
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
    def __init__(self, fixed_probs: list[float], default_threshold: float = 0.50) -> None:
        self.fixed_probs = fixed_probs
        self.default_threshold = default_threshold
        self.device = torch.device("cpu")

    def predict_batch(
        self, crops_rgb, batch_size: int = 16, threshold: float | None = None
    ) -> list[DeepfakePrediction]:
        active_th = self.default_threshold if threshold is None else threshold
        out = []
        for idx, _ in enumerate(crops_rgb):
            fp = float(self.fixed_probs[idx % len(self.fixed_probs)])
            out.append(
                DeepfakePrediction(
                    fake_prob=fp,
                    real_prob=1.0 - fp,
                    predicted_label="Fake" if fp >= active_th else "Real",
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

        tight = np.zeros((224, 224, 3), dtype=np.uint8)
        tight[:, 0] = [255, 0, 0]
        res_tight = extractor._crop_square_face(tight, 20, 20, 200, 200, margin=0.60)
        assert res_tight is not None
        assert res_tight[1] == (0, 0, 224, 224)

        assert extractor.extract_from_rgb(dummy) == []

        crop0 = Path("scratch/crop_0.jpg")
        if crop0.exists():
            faces = extractor.extract_from_image(crop0)
            assert len(faces) == 1
    finally:
        extractor.close()


def test_analyzer_ensemble_margin_and_empty_handling() -> None:
    dummy_crop = np.zeros((224, 224, 3), dtype=np.uint8)
    face = FaceCrop(crop_rgb=dummy_crop, bbox=(10, 10, 100, 100), confidence=0.9)
    stub_ex = _StubExtractor(faces=[face])
    analyzer = DeepfakeAnalyzer(
        extractor=stub_ex,  # type: ignore[arg-type]
        cnn_detector=_StubDetector([0.8], default_threshold=0.60),  # type: ignore[arg-type]
        vit_detector=_StubDetector([0.2], default_threshold=0.50),  # type: ignore[arg-type]
        cnn_weight=0.65,
    )
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    res_ens = analyzer.analyze_image(img, model_mode="ensemble", threshold=0.5, margin=0.60)
    assert stub_ex.last_margin == pytest.approx(0.60)
    assert res_ens.peak_fake_prob == pytest.approx(0.65 * 0.8 + 0.35 * 0.2)
    assert res_ens.predicted_label == "Fake"

    res_vit = analyzer.analyze_image(img, model_mode="vit", threshold=0.5)
    assert res_vit.peak_fake_prob == pytest.approx(0.2)
    assert res_vit.predicted_label == "Real"
    assert analyzer.default_threshold_for("cnn") == pytest.approx(0.60)

    empty_analyzer = DeepfakeAnalyzer(extractor=_StubExtractor(faces=[]))  # type: ignore[arg-type]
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
        extractor=_StubExtractor(video_faces=video_faces),  # type: ignore[arg-type]
        cnn_detector=_StubDetector(probs),  # type: ignore[arg-type]
        vit_detector=_StubDetector(probs),  # type: ignore[arg-type]
    )
    res = analyzer.analyze_video("unused.mp4", model_mode="cnn", pooling="top_k_mean", top_n_suspicious=2)
    assert len(res.timeline) == 5
    assert [t.frame_idx for t in res.timeline] == [0, 10, 20, 30, 40]
    assert res.video_fake_prob == pytest.approx((0.9 + 0.8 + 0.7) / 3)
    assert [s.fake_prob for s in res.top_suspicious] == pytest.approx([0.9, 0.8])


def test_cnn_and_vit_synthetic_checkpoints_and_gradcam(tmp_path: Path) -> None:
    cnn_ckpt = tmp_path / "dummy_convnext.pt"
    cnn_model = timm.create_model("convnext_tiny.in12k_ft_in1k", pretrained=False, num_classes=1)
    torch.save(
        {
            "model_name": "convnext_tiny.in12k_ft_in1k",
            "model_state_dict": cnn_model.state_dict(),
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "optimal_threshold": 0.62,
            "val_auc": 0.95,
            "epoch": 1,
        },
        cnn_ckpt,
    )
    cnn_det = CNNDeepfakeDetector(checkpoint_path=cnn_ckpt, device="cpu")
    assert cnn_det.default_threshold == pytest.approx(0.62)

    crops = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(2)]
    cnn_preds = cnn_det.predict_batch(crops, batch_size=2)
    assert len(cnn_preds) == 2
    for p in cnn_preds:
        assert 0.0 <= p.fake_prob <= 1.0
        assert p.fake_prob + p.real_prob == pytest.approx(1.0)

    cnn_cam = explain_cnn_crop(crops[0], cnn_det, target_is_fake=True)
    assert cnn_cam.overlay_rgb.shape == (224, 224, 3)
    assert cnn_cam.heatmap.shape == (224, 224)

    vit_ckpt = tmp_path / "dummy_vit_small.pt"
    vit_model = timm.create_model(
        "vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=False, num_classes=1
    )
    torch.save(
        {
            "model_name": "vit_small_patch16_224.augreg_in21k_ft_in1k",
            "model_state_dict": vit_model.state_dict(),
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "optimal_threshold": 0.58,
            "val_auc": 0.94,
            "epoch": 1,
        },
        vit_ckpt,
    )
    vit_det = ViTDeepfakeDetector(checkpoint_path=vit_ckpt, device="cpu")
    assert vit_det.backend == "timm"
    assert vit_det.default_threshold == pytest.approx(0.58)
    vit_preds = vit_det.predict_batch(crops, batch_size=2)
    assert len(vit_preds) == 2
    vit_cam = explain_vit_crop(crops[0], vit_det, target_is_fake=True)
    assert vit_cam.overlay_rgb.shape == (224, 224, 3)
    assert vit_cam.heatmap.shape == (224, 224)


def test_training_helpers_norm_smoothing_and_calibration() -> None:
    vit_m = timm.create_model(
        "vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=False, num_classes=1
    )
    mean, std = resolve_model_norm(vit_m)
    assert mean == pytest.approx([0.5, 0.5, 0.5])
    assert std == pytest.approx([0.5, 0.5, 0.5])

    down = RandomDownscaleUpscale(min_size=64, max_size=128, out_size=224, p=1.0)
    t_img = torch.randint(0, 255, (3, 224, 224), dtype=torch.uint8)
    assert down(t_img).shape == (3, 224, 224)

    train_df = pd.DataFrame([
        {"source": "ff_c23", "label": 0},
        {"source": "ff_c23", "label": 1},
        {"source": "openfake", "label": 0},
        {"source": "openfake", "label": 1},
    ])
    sampler = build_domain_sampler(train_df)
    assert len(sampler) == 4

    ds = TensorDataset(torch.randn(4, 3, 224, 224), torch.tensor([0.0, 1.0, 0.0, 1.0]))
    ld = DataLoader(ds, batch_size=2)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(vit_m.parameters(), lr=1e-3)
    loss, acc, auc = run_one_epoch(
        vit_m, ld, crit, torch.device("cpu"), optimizer=opt, label_smoothing=0.05
    )
    assert np.isfinite(loss) and 0.0 <= acc <= 1.0 and 0.0 <= auc <= 1.0

    opt_th, j = compute_optimal_threshold([0, 0, 1, 1], [0.2, 0.65, 0.72, 0.9])
    assert 0.65 < opt_th <= 0.72
    assert j == pytest.approx(1.0)

    opt_th2, j2 = compute_optimal_threshold([0, 0, 1, 1], [0.2, 0.75, 0.60, 0.9])
    assert 0.2 < opt_th2 <= 0.60
    assert j2 == pytest.approx(0.5)


def test_celebdf_label_inversion_and_binary_metrics(tmp_path: Path) -> None:
    list_file = tmp_path / "List_of_testing_videos.txt"
    list_file.write_text(
        "1 YouTube-real/00001.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n",
        encoding="utf-8",
    )
    items = load_celebdf_test_list(tmp_path)
    assert items[0][1] == 0
    assert items[1][1] == 1

    metrics = compute_binary_metrics(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]), threshold=0.5
    )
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


def test_openfake_filters_prenorm_and_sanity_audit(tmp_path: Path) -> None:
    assert is_photorealistic_openfake("real", "laion", "real") is True
    assert is_photorealistic_openfake("fake", "flux.1-dev", "base") is True
    assert is_photorealistic_openfake("fake", "animagine-xl-4.0", "base") is False
    assert is_photorealistic_openfake("fake", "studio-ghibli-wan2.1-t2v-14b-v1.0", "video") is False
    assert is_photorealistic_openfake("fake", "sd-3.5", "base-watermarked") is False

    buf = io.BytesIO()
    Image.new("RGB", (2400, 1600), color=(120, 80, 60)).save(buf, format="PNG")
    res = prenormalize_openfake_image(buf.getvalue(), key_str="abc123")
    assert res is not None
    norm_img, orig_w, orig_h, q = res
    assert orig_w == 2400 and orig_h == 1600
    assert max(norm_img.size) == 1024
    assert 75 <= q <= 95

    margins = [deterministic_wide_margin(f"id_{i}") for i in range(200)]
    assert 0.08 <= sum(m == 0.60 for m in margins) / len(margins) <= 0.22

    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (224, 224), color=(10, 20, 30)).save(img_a)
    Image.new("RGB", (224, 224), color=(40, 50, 60)).save(img_b)

    clean_df = pd.DataFrame([
        {
            "img_path": str(img_a),
            "label": 0,
            "method": "original",
            "group_id": "g1",
            "source": "ff_c23",
            "split": "train",
            "margin_used": 0.30,
            "orig_w": 640,
            "orig_h": 480,
        },
        {
            "img_path": str(img_b),
            "label": 1,
            "method": "Deepfakes",
            "group_id": "g2",
            "source": "ff_c23",
            "split": "val",
            "margin_used": 0.30,
            "orig_w": 640,
            "orig_h": 480,
        },
    ])
    md = run_sanity_audit(clean_df, audit_path=tmp_path / "audit.md")
    assert "PASSED" in md

    leaked_df = clean_df.copy()
    leaked_df.loc[1, "group_id"] = "g1"
    with pytest.raises(AssertionError):
        run_sanity_audit(leaked_df, audit_path=tmp_path / "audit_fail.md")
