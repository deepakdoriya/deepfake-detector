from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
from torchvision.transforms import v2
from transformers import AutoImageProcessor, AutoModelForImageClassification


@dataclass
class DeepfakePrediction:
    fake_prob: float
    real_prob: float
    predicted_label: str
    confidence: float


DEFAULT_MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
DEFAULT_VIT_CHECKPOINT = Path("weights/vit_small_deepfake_v2.pt")


class ViTDeepfakeDetector:
    """Transformer deepfake classifier loading fine-tuned timm ViT-Small v2 (or legacy HF ViT)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        hf_repo_id: str | None = None,
        hf_filename: str = "vit_small_deepfake_v2.pt",
        model_id: str | None = None,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_id = model_id or DEFAULT_MODEL_ID

        resolved_ckpt = self._resolve_timm_checkpoint(
            checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None,
            hf_repo_id=hf_repo_id,
            hf_filename=hf_filename,
            force_legacy_hf=(model_id is not None),
        )

        if resolved_ckpt is not None:
            self.backend = "timm"
            self.checkpoint_path: Path | None = resolved_ckpt
            chkpt = torch.load(resolved_ckpt, map_location=self.device, weights_only=True)
            self.model_name: str = chkpt.get(
                "model_name", "vit_small_patch16_224.augreg_in21k_ft_in1k"
            )
            self.val_auc: float | None = chkpt.get("val_auc")
            self.trained_epoch: int | None = chkpt.get("epoch")
            self.mean: list[float] = [float(x) for x in chkpt.get("mean", [0.5, 0.5, 0.5])]
            self.std: list[float] = [float(x) for x in chkpt.get("std", [0.5, 0.5, 0.5])]
            self.default_threshold: float = float(chkpt.get("optimal_threshold", 0.50))

            self.model = timm.create_model(self.model_name, pretrained=False, num_classes=1)
            self.model.load_state_dict(chkpt["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()

            self.transform = v2.Compose([
                v2.ToImage(),
                v2.Resize((224, 224), antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=self.mean, std=self.std),
            ])
            self.processor = None
            self.fake_idx, self.real_idx = 1, 0
        else:
            self.backend = "hf"
            self.checkpoint_path = None
            self.model_name = self.model_id
            self.val_auc = None
            self.trained_epoch = None
            self.mean = [0.5, 0.5, 0.5]
            self.std = [0.5, 0.5, 0.5]
            self.default_threshold = 0.50
            self.transform = None
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageClassification.from_pretrained(self.model_id)
            self.model.to(self.device)
            self.model.eval()
            self.fake_idx, self.real_idx = self._resolve_label_indices(
                self.model.config.id2label
            )

    @staticmethod
    def _resolve_timm_checkpoint(
        checkpoint_path: Path | None,
        hf_repo_id: str | None,
        hf_filename: str,
        force_legacy_hf: bool,
    ) -> Path | None:
        if force_legacy_hf:
            return None
        if checkpoint_path is not None:
            if checkpoint_path.exists():
                return checkpoint_path
            if hf_repo_id is not None:
                from huggingface_hub import hf_hub_download

                return Path(hf_hub_download(repo_id=hf_repo_id, filename=hf_filename))
            raise FileNotFoundError(
                f"ViT checkpoint not found at '{checkpoint_path}' and no hf_repo_id fallback provided."
            )
        if DEFAULT_VIT_CHECKPOINT.exists():
            return DEFAULT_VIT_CHECKPOINT
        if hf_repo_id is not None:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(repo_id=hf_repo_id, filename=hf_filename))
        return None

    def _resolve_label_indices(self, id2label: dict[int, str]) -> tuple[int, int]:
        fake_idx, real_idx = None, None
        for idx, label in id2label.items():
            low = label.lower()
            if any(k in low for k in ("fake", "ai", "manipulated", "synthetic")):
                fake_idx = int(idx)
            elif any(k in low for k in ("real", "human", "authentic")):
                real_idx = int(idx)
        if fake_idx is None or real_idx is None:
            raise ValueError(f"Could not resolve labels from {id2label}")
        return fake_idx, real_idx

    def predict_batch(
        self,
        crops_rgb: list[np.ndarray],
        batch_size: int = 16,
        threshold: float | None = None,
    ) -> list[DeepfakePrediction]:
        if not crops_rgb:
            return []

        active_th = self.default_threshold if threshold is None else threshold
        results: list[DeepfakePrediction] = []
        use_amp = self.device.type == "cuda"

        if self.backend == "timm":
            assert self.transform is not None
            for start in range(0, len(crops_rgb), batch_size):
                chunk = crops_rgb[start : start + batch_size]
                tensors = [
                    self.transform(np.array(crop, dtype=np.uint8, copy=True))
                    for crop in chunk
                ]
                batch = torch.stack(tensors, dim=0).to(self.device, non_blocking=use_amp)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = self.model(batch).squeeze(-1)
                        fake_probs = torch.sigmoid(logits).float()
                for fp in fake_probs.cpu().tolist():
                    fake_p = float(fp)
                    real_p = 1.0 - fake_p
                    label = "Fake" if fake_p >= active_th else "Real"
                    results.append(
                        DeepfakePrediction(
                            fake_prob=fake_p,
                            real_prob=real_p,
                            predicted_label=label,
                            confidence=max(fake_p, real_p),
                        )
                    )
            return results

        assert self.processor is not None
        for start in range(0, len(crops_rgb), batch_size):
            chunk = crops_rgb[start : start + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
            for row in probs.cpu().tolist():
                fake_p = float(row[self.fake_idx])
                real_p = float(row[self.real_idx])
                label = "Fake" if fake_p >= active_th else "Real"
                results.append(
                    DeepfakePrediction(
                        fake_prob=fake_p,
                        real_prob=real_p,
                        predicted_label=label,
                        confidence=max(fake_p, real_p),
                    )
                )
        return results


if __name__ == "__main__":
    import time
    from src.face_extractor import FaceExtractor

    detector = ViTDeepfakeDetector()
    print(f"Loaded ViT backend={detector.backend} ({detector.model_name}) on {detector.device}")
    extractor = FaceExtractor()
    try:
        for img_path in ("scratch/test_ai.jpg", "scratch/crop_0.jpg"):
            if Path(img_path).exists():
                faces = extractor.extract_from_image(img_path)
                preds = detector.predict_batch([f.crop_rgb for f in faces])
                for i, pred in enumerate(preds):
                    print(
                        f"{img_path} Face {i}: {pred.predicted_label} "
                        f"(fake={pred.fake_prob:.3f}, real={pred.real_prob:.3f})"
                    )
        if Path("scratch/test_video.mp4").exists():
            t0 = time.perf_counter()
            vid = extractor.extract_from_video("scratch/test_video.mp4")
            vid_preds = detector.predict_batch([f.crop_rgb for f in vid.faces])
            elapsed = time.perf_counter() - t0
            print(
                f"Video: {len(vid_preds)} crops scored in {elapsed:.2f}s "
                f"| max fake={max(p.fake_prob for p in vid_preds):.3f}"
            )
    finally:
        extractor.close()
