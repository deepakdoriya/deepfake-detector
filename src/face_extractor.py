import cv2
import numpy as np
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from dataclasses import dataclass


@dataclass
class FaceCrop:
    crop_rgb: np.ndarray                # 224x224x3 RGB uint8 array
    bbox: tuple[int, int, int, int]     # (x1, y1, x2, y2) on original image
    confidence: float
    frame_idx: int | None = None        # None for single images, int for video
    timestamp_sec: float | None = None

@dataclass
class VideoExtractionResult:
    faces: list[FaceCrop]               # all the faces across all sampled frames of video 
    total_frames_sampled: int           # number of frames sampled
    frames_with_faces: int              # number of sampled frames with faces
    fps: float                          # fps of video (30, if metadata broken)
    duration_sec: float

class FaceExtractor:
    def __init__(self,
        model_path: str | Path = "weights/blaze_face_full_range.tflite",
        margin: float = 0.30,
        min_confidence: float = 0.55,
        min_face_size: int = 40,
        max_faces: int = 8,
        output_size: int = 224,) -> None:

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.margin = margin
        self.min_confidence = min_confidence
        self.min_face_size = min_face_size
        self.max_faces = max_faces
        self.output_size = output_size

        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.FaceDetectorOptions(base_options=base_options, running_mode=vision.RunningMode.IMAGE, min_detection_confidence=min_confidence)
        
        self.detector = vision.FaceDetector.create_from_options(options)

    def close(self) -> None:
        self.detector.close()
    
    def _crop_square_face(
            self,
            rgb_image: np.ndarray,
            x: int,
            y: int,
            w: int,
            h: int,
            margin: float | None = None,
        ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:

        """
            Find the center of the detected face and convert it to a 1:1 square crop
            with extra margin to keep jawline, hair border, and ear.
            Clamp the square cleanly inside original image bounds (no synthetic edge padding)
            so we avoid edge-smear artifacts, then resize to output_size x output_size.
        """
        img_h, img_w = rgb_image.shape[:2]
        if img_h == 0 or img_w == 0:
            return None

        active_margin = self.margin if margin is None else margin
        cx, cy = x + w / 2.0, y + h / 2.0

        side = min(int(round(max(w, h) * (1.0 + active_margin))), img_w, img_h)
        if side <= 0:
            return None

        half = side / 2.0
        x1 = max(0, min(img_w - side, int(round(cx - half))))
        y1 = max(0, min(img_h - side, int(round(cy - half))))
        x2, y2 = x1 + side, y1 + side

        crop = rgb_image[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        interp = cv2.INTER_AREA if crop.shape[0] > self.output_size else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (self.output_size, self.output_size), interpolation=interp)

        return resized, (x1, y1, x2, y2)

    def _collect_valid_detections(
            self,
            detections,
            img_w: int,
            img_h: int,
            offset: int = 0,
    ) -> list[tuple[int, int, int, int, float]]:
        valid: list[tuple[int, int, int, int, float]] = []
        for det in detections or []:
            score = float(det.categories[0].score)
            box = det.bounding_box
            ox = int(box.origin_x) - offset
            oy = int(box.origin_y) - offset
            bw = int(box.width)
            bh = int(box.height)
            if score < self.min_confidence or min(bw, bh) < self.min_face_size:
                continue
            if min(ox + bw, img_w) <= max(ox, 0) or min(oy + bh, img_h) <= max(oy, 0):
                continue
            valid.append((ox, oy, bw, bh, score))
        return valid

    def extract_from_rgb(self, 
            rgb_image: np.ndarray, 
            frame_idx: int | None = None,
            margin: float | None = None,
    ) -> list[FaceCrop] :
        """
            Run MediaPipe BlazeFace full-range on the RGB image and filter detections by
            min_confidence and min_face_size. If no face passes on tight close-up frames,
            pad a temporary +35% canvas ONLY for detection and map coordinates back to
            crop clean unpadded pixels as FaceCrop objects.
        """
        rgb_contiguous = np.ascontiguousarray(rgb_image, dtype=np.uint8)
        img_h, img_w = rgb_contiguous.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contiguous)
        result = self.detector.detect(mp_image)
        valid = self._collect_valid_detections(result.detections, img_w=img_w, img_h=img_h)

        if not valid:
            pad = int(round(0.35 * max(img_h, img_w)))
            if pad > 0:
                padded = cv2.copyMakeBorder(
                    rgb_contiguous,
                    pad,
                    pad,
                    pad,
                    pad,
                    borderType=cv2.BORDER_CONSTANT,
                    value=(128, 128, 128),
                )
                pad_mp = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(padded, dtype=np.uint8),
                )
                pad_res = self.detector.detect(pad_mp)
                valid = self._collect_valid_detections(
                    pad_res.detections, img_w=img_w, img_h=img_h, offset=pad
                )

        if not valid:
            return []

        valid.sort(key=lambda b: b[2] * b[3], reverse=True)
        valid = valid[:self.max_faces]
        
        faces: list[FaceCrop] = []

        for ox, oy, bw, bh, score in valid:
            cropped = self._crop_square_face(rgb_contiguous, ox, oy, bw, bh, margin=margin)
            if cropped is None:
                continue
            crop_rgb, bbox = cropped
            faces.append(FaceCrop(crop_rgb=crop_rgb, bbox=bbox, confidence=score, frame_idx=frame_idx))
        return faces

    def extract_from_image(self,
                           image_path: str | Path,
                           margin: float | None = None,
    ) -> list[FaceCrop] :
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.extract_from_rgb(rgb, frame_idx=None, margin=margin)

    def extract_from_video(self,
                           video_path: str | Path,
                           rate: float = 2.0,
                           n_min: int = 16,
                           n_max: int = 40,
                           max_dur: float = 120.0,
    ) -> VideoExtractionResult:
        """
            first we sample the video frams according to thresholds
            then we use the extract_from_rgb function to extract the cropped face
            returns VideoExtraction result object
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        try:
            raw_fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            fps = raw_fps if (np.isfinite(raw_fps) and raw_fps > 0) else 30.0
            if total <= 0: 
                raise ValueError(f"Invalid frame count ({total}) in {video_path}")

            last = min(total, int(max_dur * fps))
            n = min(int(np.clip((last / fps) * rate, n_min, n_max)), last)
            edges = np.linspace(0, last, n + 1)
            targets = {int((a + b) / 2) for a, b in zip(edges[:-1], edges[1:])}

            faces: list[FaceCrop] = []
            frames_sampled = 0
            frames_with_faces = 0
            idx = 0

            while idx < last and frames_sampled < len(targets):
                if not cap.grab(): break
                if idx in targets:
                    ok, frame_bgr = cap.retrieve()
                    if ok:
                        frames_sampled += 1
                        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                        ts_sec = round(pos_ms / 1000.0, 3) if (np.isfinite(pos_ms) and pos_ms > 0) else round(idx / fps, 3)

                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        frame_faces = self.extract_from_rgb(frame_rgb, frame_idx=idx)

                        for f in frame_faces: f.timestamp_sec = ts_sec

                        if frame_faces:
                            frames_with_faces += 1
                            faces.extend(frame_faces)
                idx += 1
            duration_sec = round(total / fps, 2)

            return VideoExtractionResult(
                faces=faces,
                total_frames_sampled=frames_sampled,
                frames_with_faces=frames_with_faces,
                fps=float(fps),
                duration_sec=duration_sec,
            )
        finally:
            cap.release()
        
if __name__ == "__main__":
    extractor = FaceExtractor()
    print("FaceExtractor initialized cleanly!")

    base = Path("data/stylegan_140k/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/train")
    for label in ["real", "fake"]:
        paths = list((base / label).glob("*.jpg"))[:5]
        for i, p in enumerate(paths):
            faces = extractor.extract_from_image(p)
            print(f"{label}[{i}] {p.name}: detected={len(faces)}", end="")
            if faces:
                f = faces[0]
                print(f", conf={f.confidence:.3f}, bbox={f.bbox}")
                out = cv2.cvtColor(f.crop_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(f"scratch/140k_{label}_{i}.jpg", out)
            else:
                print(" <-- MISSED")


    extractor.close()
