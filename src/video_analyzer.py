import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from src.face_extractor import FaceCrop, FaceExtractor
from src.models.cnn_detector import CNNDeepfakeDetector
from src.models.vit_detector import ViTDeepfakeDetector

ModelMode = Literal["ensemble", "cnn", "vit"]
PoolingMode = Literal["top_k_mean", "mean", "max"]


@dataclass
class FaceAnalysis:
    face: FaceCrop
    fake_prob: float
    real_prob: float
    predicted_label: str
    cnn_fake_prob: float | None = None
    vit_fake_prob: float | None = None


@dataclass
class FrameScore:
    frame_idx: int
    timestamp_sec: float
    peak_fake_prob: float
    face_count: int


@dataclass
class ImageAnalysisResult:
    faces: list[FaceAnalysis]
    peak_fake_prob: float
    flagged_count: int
    predicted_label: str
    model_mode: str
    threshold: float


@dataclass
class VideoAnalysisResult:
    video_path: str
    predicted_label: str
    video_fake_prob: float
    pooling: str
    threshold: float
    model_mode: str
    fps: float
    duration_sec: float
    total_frames_sampled: int
    frames_with_faces: int
    faces: list[FaceAnalysis]
    timeline: list[FrameScore]
    top_suspicious: list[FaceAnalysis]


def pool_frame_scores(
    scores: list[float],
    pooling: PoolingMode = "top_k_mean",
    top_k_fraction: float = 0.25,
    min_k: int = 3,
) -> float:
    """Aggregate per-frame peak fake scores into a single video-level score."""
    if not scores:
        return 0.0
    if pooling == "mean":
        return float(sum(scores) / len(scores))
    if pooling == "max":
        return float(max(scores))
    if pooling == "top_k_mean":
        k = min(len(scores), max(min_k, int(math.ceil(top_k_fraction * len(scores)))))
        top_scores = sorted(scores, reverse=True)[:k]
        return float(sum(top_scores) / len(top_scores))
    raise ValueError(f"Unsupported pooling mode: {pooling}")


class DeepfakeAnalyzer:
    """Unified image & video analyzer combining MediaPipe extraction with CNN/ViT models."""

    def __init__(
        self,
        extractor: FaceExtractor | None = None,
        cnn_detector: CNNDeepfakeDetector | None = None,
        vit_detector: ViTDeepfakeDetector | None = None,
        cnn_weight: float = 0.65,
        hf_repo_id: str | None = None,
        vit_hf_repo_id: str | None = None,
    ) -> None:
        if not 0.0 <= cnn_weight <= 1.0:
            raise ValueError(f"cnn_weight must be in [0, 1], got {cnn_weight}")
        self.extractor = extractor
        self.owns_extractor = extractor is None
        self.cnn_detector = cnn_detector
        self.vit_detector = vit_detector
        self.cnn_weight = cnn_weight
        self.hf_repo_id = hf_repo_id
        self.vit_hf_repo_id = vit_hf_repo_id

    def get_extractor(self) -> FaceExtractor:
        if self.extractor is None:
            self.extractor = FaceExtractor(max_faces=10)
        return self.extractor

    def get_cnn_detector(self) -> CNNDeepfakeDetector:
        if self.cnn_detector is None:
            self.cnn_detector = CNNDeepfakeDetector(hf_repo_id=self.hf_repo_id)
        return self.cnn_detector

    def get_vit_detector(self) -> ViTDeepfakeDetector:
        if self.vit_detector is None:
            self.vit_detector = ViTDeepfakeDetector(hf_repo_id=self.vit_hf_repo_id)
        return self.vit_detector

    def default_threshold_for(
        self,
        model_mode: ModelMode,
        cnn_weight: float | None = None,
    ) -> float:
        if model_mode == "cnn":
            return float(getattr(self.get_cnn_detector(), "default_threshold", 0.50))
        if model_mode == "vit":
            return float(getattr(self.get_vit_detector(), "default_threshold", 0.50))
        weight = self.cnn_weight if cnn_weight is None else cnn_weight
        th_c = float(getattr(self.get_cnn_detector(), "default_threshold", 0.50))
        th_v = float(getattr(self.get_vit_detector(), "default_threshold", 0.50))
        return round(weight * th_c + (1.0 - weight) * th_v, 3)

    def close(self) -> None:
        if self.owns_extractor and self.extractor is not None:
            self.extractor.close()
            self.extractor = None

    def score_crops(
        self,
        faces: list[FaceCrop],
        model_mode: ModelMode = "ensemble",
        threshold: float | None = None,
        batch_size: int = 32,
        cnn_weight: float | None = None,
    ) -> list[FaceAnalysis]:
        """Run CNN, ViT, or weighted ensemble inference over extracted FaceCrop objects."""
        if not faces:
            return []
        if model_mode not in ("ensemble", "cnn", "vit"):
            raise ValueError(f"Unsupported model_mode: {model_mode}")

        weight = self.cnn_weight if cnn_weight is None else cnn_weight
        active_th = (
            self.default_threshold_for(model_mode, cnn_weight=weight)
            if threshold is None
            else threshold
        )
        crops_rgb = [f.crop_rgb for f in faces]

        cnn_probs: list[float | None] = [None] * len(faces)
        vit_probs: list[float | None] = [None] * len(faces)

        if model_mode in ("ensemble", "cnn"):
            cnn_preds = self.get_cnn_detector().predict_batch(
                crops_rgb, batch_size=batch_size, threshold=active_th
            )
            cnn_probs = [p.fake_prob for p in cnn_preds]

        if model_mode in ("ensemble", "vit"):
            vit_preds = self.get_vit_detector().predict_batch(
                crops_rgb, batch_size=min(batch_size, 16), threshold=active_th
            )
            vit_probs = [p.fake_prob for p in vit_preds]

        analyses: list[FaceAnalysis] = []
        for face, c_prob, v_prob in zip(faces, cnn_probs, vit_probs):
            if model_mode == "cnn":
                assert c_prob is not None
                fake_p = c_prob
            elif model_mode == "vit":
                assert v_prob is not None
                fake_p = v_prob
            else:
                assert c_prob is not None and v_prob is not None
                fake_p = weight * c_prob + (1.0 - weight) * v_prob

            label = "Fake" if fake_p >= active_th else "Real"
            analyses.append(
                FaceAnalysis(
                    face=face,
                    fake_prob=float(fake_p),
                    real_prob=float(1.0 - fake_p),
                    predicted_label=label,
                    cnn_fake_prob=c_prob,
                    vit_fake_prob=v_prob,
                )
            )
        return analyses

    def analyze_image(
        self,
        rgb_image: np.ndarray,
        model_mode: ModelMode = "ensemble",
        threshold: float | None = None,
        max_faces: int = 8,
        cnn_weight: float | None = None,
        margin: float | None = None,
    ) -> ImageAnalysisResult:
        """Detect faces in an RGB image and classify each face."""
        faces = self.get_extractor().extract_from_rgb(rgb_image, margin=margin)[:max_faces]
        if not faces:
            return ImageAnalysisResult(
                faces=[],
                peak_fake_prob=0.0,
                flagged_count=0,
                predicted_label="No Face Detected",
                model_mode=model_mode,
                threshold=0.50 if threshold is None else threshold,
            )

        active_th = (
            self.default_threshold_for(model_mode, cnn_weight=cnn_weight)
            if threshold is None
            else threshold
        )

        analyses = self.score_crops(
            faces, model_mode=model_mode, threshold=active_th, cnn_weight=cnn_weight
        )
        peak_fake = max(a.fake_prob for a in analyses)
        flagged = sum(1 for a in analyses if a.fake_prob >= active_th)
        label = "Fake" if peak_fake >= active_th else "Real"
        return ImageAnalysisResult(
            faces=analyses,
            peak_fake_prob=float(peak_fake),
            flagged_count=flagged,
            predicted_label=label,
            model_mode=model_mode,
            threshold=active_th,
        )

    def analyze_video(
        self,
        video_path: str | Path,
        model_mode: ModelMode = "ensemble",
        threshold: float | None = None,
        pooling: PoolingMode = "top_k_mean",
        rate: float = 2.0,
        n_min: int = 16,
        n_max: int = 40,
        max_dur: float = 120.0,
        top_n_suspicious: int = 4,
        cnn_weight: float | None = None,
    ) -> VideoAnalysisResult:
        """Sample frames from video, score all detected faces, and pool across time."""
        vid = self.get_extractor().extract_from_video(
            video_path, rate=rate, n_min=n_min, n_max=n_max, max_dur=max_dur
        )
        if not vid.faces:
            return VideoAnalysisResult(
                video_path=str(video_path),
                predicted_label="No Face Detected",
                video_fake_prob=0.0,
                pooling=pooling,
                threshold=0.50 if threshold is None else threshold,
                model_mode=model_mode,
                fps=vid.fps,
                duration_sec=vid.duration_sec,
                total_frames_sampled=vid.total_frames_sampled,
                frames_with_faces=0,
                faces=[],
                timeline=[],
                top_suspicious=[],
            )

        active_th = (
            self.default_threshold_for(model_mode, cnn_weight=cnn_weight)
            if threshold is None
            else threshold
        )
        analyses = self.score_crops(
            vid.faces, model_mode=model_mode, threshold=active_th, cnn_weight=cnn_weight
        )

        by_frame: dict[int, list[FaceAnalysis]] = defaultdict(list)
        for item in analyses:
            f_idx = item.face.frame_idx if item.face.frame_idx is not None else -1
            by_frame[f_idx].append(item)

        timeline: list[FrameScore] = []
        for f_idx in sorted(by_frame.keys()):
            items = by_frame[f_idx]
            ts = items[0].face.timestamp_sec if items[0].face.timestamp_sec is not None else 0.0
            peak = max(a.fake_prob for a in items)
            timeline.append(
                FrameScore(
                    frame_idx=f_idx,
                    timestamp_sec=float(ts),
                    peak_fake_prob=float(peak),
                    face_count=len(items),
                )
            )

        video_fake_prob = pool_frame_scores(
            [fs.peak_fake_prob for fs in timeline], pooling=pooling
        )
        predicted_label = "Fake" if video_fake_prob >= active_th else "Real"
        top_suspicious = sorted(
            analyses, key=lambda a: a.fake_prob, reverse=True
        )[:top_n_suspicious]

        return VideoAnalysisResult(
            video_path=str(video_path),
            predicted_label=predicted_label,
            video_fake_prob=float(video_fake_prob),
            pooling=pooling,
            threshold=active_th,
            model_mode=model_mode,
            fps=vid.fps,
            duration_sec=vid.duration_sec,
            total_frames_sampled=vid.total_frames_sampled,
            frames_with_faces=vid.frames_with_faces,
            faces=analyses,
            timeline=timeline,
            top_suspicious=top_suspicious,
        )


if __name__ == "__main__":
    analyzer = DeepfakeAnalyzer()
    try:
        for img_path in ("scratch/crop_0.jpg", "scratch/test_ai.jpg"):
            p = Path(img_path)
            if p.exists():
                img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                res = analyzer.analyze_image(img, model_mode="cnn")
                print(
                    f"Image {p}: {res.predicted_label} "
                    f"(peak={res.peak_fake_prob:.3f}, th={res.threshold:.3f})"
                )

        celeb_root = Path("data/celeb_df/celeb-df-v2")
        for sample_vid in [
            celeb_root / "YouTube-real/00170.mp4",
            celeb_root / "Celeb-synthesis/id37_id21_0000.mp4",
        ]:
            if sample_vid.exists():
                v_res = analyzer.analyze_video(sample_vid, model_mode="cnn")
                print(
                    f"Video {sample_vid.name}: {v_res.predicted_label} "
                    f"score={v_res.video_fake_prob:.3f} (th={v_res.threshold:.3f}) | "
                    f"frames={v_res.frames_with_faces}/{v_res.total_frames_sampled}"
                )
    finally:
        analyzer.close()
