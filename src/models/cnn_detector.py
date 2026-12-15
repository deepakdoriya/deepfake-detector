from pathlib import Path

import numpy as np
import timm
import torch
from torchvision.transforms import v2

from src.models.vit_detector import DeepfakePrediction

DEFAULT_CHECKPOINT_PATH = Path("weights/convnext_tiny_deepfake_v2.pt")
FALLBACK_V1_CHECKPOINT_PATH = Path("weights/convnext_tiny_deepfake.pt")


class CNNDeepfakeDetector:
    """Inference wrapper for our fine-tuned ConvNeXt-Tiny deepfake detector."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        hf_repo_id: str | None = None,
        hf_filename: str = "convnext_tiny_deepfake_v2.pt",
        device: str | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.checkpoint_path = self._resolve_checkpoint(
            checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None,
            hf_repo_id=hf_repo_id,
            hf_filename=hf_filename,
        )

        chkpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.model_name: str = chkpt.get("model_name", "convnext_tiny")
        self.val_auc: float | None = chkpt.get("val_auc")
        self.trained_epoch: int | None = chkpt.get("epoch")
        self.mean: list[float] = [float(x) for x in chkpt.get("mean", [0.485, 0.456, 0.406])]
        self.std: list[float] = [float(x) for x in chkpt.get("std", [0.229, 0.224, 0.225])]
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

    @staticmethod
    def _resolve_checkpoint(
        checkpoint_path: Path | None,
        hf_repo_id: str | None,
        hf_filename: str,
    ) -> Path:
        if checkpoint_path is not None:
            if checkpoint_path.exists():
                return checkpoint_path
            if hf_repo_id is not None:
                from huggingface_hub import hf_hub_download

                return Path(hf_hub_download(repo_id=hf_repo_id, filename=hf_filename))
            raise FileNotFoundError(
                f"CNN checkpoint not found at '{checkpoint_path}' and no hf_repo_id fallback was provided."
            )

        if DEFAULT_CHECKPOINT_PATH.exists():
            return DEFAULT_CHECKPOINT_PATH
        if hf_repo_id is not None:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(repo_id=hf_repo_id, filename=hf_filename))
        if FALLBACK_V1_CHECKPOINT_PATH.exists():
            return FALLBACK_V1_CHECKPOINT_PATH
        raise FileNotFoundError(
            f"CNN checkpoint not found at '{DEFAULT_CHECKPOINT_PATH}' or '{FALLBACK_V1_CHECKPOINT_PATH}'."
        )

    def predict_batch(
        self,
        crops_rgb: list[np.ndarray],
        batch_size: int = 32,
        threshold: float | None = None,
    ) -> list[DeepfakePrediction]:
        if not crops_rgb:
            return []

        active_th = self.default_threshold if threshold is None else threshold
        results: list[DeepfakePrediction] = []
        use_amp = self.device.type == "cuda"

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


if __name__ == "__main__":
    import time
    from src.face_extractor import FaceExtractor

    detector = CNNDeepfakeDetector()
    size_mb = detector.checkpoint_path.stat().st_size / (1024 * 1024)
    print(
        f"Loaded {detector.model_name} from {detector.checkpoint_path} "
        f"({size_mb:.1f} MB, epoch={detector.trained_epoch}, val_auc={detector.val_auc}, "
        f"th={detector.default_threshold:.3f}) on {detector.device}"
    )

    extractor = FaceExtractor()
    try:
        for img_path in ("scratch/test_ai.jpg", "scratch/crop_0.jpg", "scratch/crop_1.jpg"):
            if Path(img_path).exists():
                faces = extractor.extract_from_image(img_path)
                preds = detector.predict_batch([f.crop_rgb for f in faces])
                print(f"\nImage {img_path}: {len(preds)} face(s)")
                for i, pred in enumerate(preds):
                    print(
                        f"  Face {i}: {pred.predicted_label} "
                        f"(fake={pred.fake_prob:.3f}, real={pred.real_prob:.3f})"
                    )

        vid_path = Path("scratch/test_video.mp4")
        if vid_path.exists():
            t0 = time.perf_counter()
            vid = extractor.extract_from_video(vid_path)
            vid_preds = detector.predict_batch([f.crop_rgb for f in vid.faces])
            elapsed = time.perf_counter() - t0
            print(
                f"\nVideo {vid_path}: {len(vid_preds)} crops scored in {elapsed:.2f}s "
                f"| max fake={max(p.fake_prob for p in vid_preds):.3f}"
            )
    finally:
        extractor.close()
