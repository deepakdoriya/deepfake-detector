import torch
import numpy as np

from dataclasses import dataclass
from transformers import AutoImageProcessor, AutoModelForImageClassification

@dataclass
class DeepfakePrediction:
    fake_prob: float
    real_prob: float
    predicted_label: str
    confidence: float

DEFAULT_MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"

class ViTDeepfakeDetector:
    def __init__(self,
                  model_id: str = DEFAULT_MODEL_ID,
                  device: str | None = None
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        self.fake_idx, self.real_idx = self._resolve_label_indices(self.model.config.id2label)

    @staticmethod
    def _resolve_label_indices(id2label: dict[int, str]) -> tuple[int, int]:
        """
            Different models use different conventions for fake or real labelling 
            so we made a function to resolve the label indices (i.e, which indices means 
            fake and real)
        """
        fake_idx, real_idx = None, None
        for idx, label in id2label.items():
            low = label.lower()
            if any(k in low for k in ("fake", "ai", "manipulated", "synthetic")): fake_idx = int(idx)
            elif any(k in low for k in ("real", "human", "authentic")): real_idx = int(idx)
        if fake_idx is None or real_idx is None: raise ValueError(f"Could not resolve labels from {id2label}")
        
        return fake_idx, real_idx

    def predict_batch(self,
                      crops_rgb: list[np.ndarray],
                      batch_size: int = 16,
                      threshold: float = 0.5
    ) -> list[DeepfakePrediction]:
        """
            First we divide the images into batches for processing for less load on device
            (prevents spikes during on long videos), then we 
        """
        if not crops_rgb: return []
        
        results: list[DeepfakePrediction] = []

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
                label = "Fake" if fake_p >= threshold else "Real"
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

    extractor = FaceExtractor()
    detector = ViTDeepfakeDetector()

    #1. Testing on photo
    faces = extractor.extract_from_image("scratch/test_ai.jpg")
    preds = detector.predict_batch([f.crop_rgb for f in faces])
    for i, pred in enumerate(preds):
        print(f"Photo Face {i}: {pred.predicted_label} (fake={pred.fake_prob:.3f}, real={pred.real_prob:.3f})")

    #2. Testing on video & checking time elapsed
    t0 = time.perf_counter()
    vid = extractor.extract_from_video("scratch/test_video.mp4")
    vid_preds = detector.predict_batch([f.crop_rgb for f in vid.faces])
    elapsed = time.perf_counter() - t0
    print(f"Video: {len(vid_preds)} crops scored in {elapsed:.2f}s | max fake={max(p.fake_prob for p in vid_preds):.3f}")

    extractor.close()
