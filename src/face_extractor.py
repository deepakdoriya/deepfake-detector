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
            self, rgb_image: np.ndarray, x: int, y: int, w: int, h: int
        ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:

        """
            First we find the center of face then convert it to a 1:1 square crop
            add margin to keep jawline, hair border and ear
            ->in case the square hung off the image we copy the image pixels using cv2
            so image stays a square without stretching
            Finally we shrink or enlarge image to output size 224x224 if image is smaller
            or larger then that

            returns - the croppped image and the coordinates of cropped face (for making
            green/red boxes around faces to identify which face is fake or real in case
            of images with multiple faces)


        """
        img_h, img_w = rgb_image.shape[:2]
        cx, cy = x + w / 2.0, y + h / 2.0

        side = int(round(max(w, h) * (1.0 + self.margin)))
        half = side / 2.0
        x1, y1 = int(round(cx - half)), int(round(cy - half))
        x2, y2 = x1 + side, y1 + side

        clamped_x1, clamped_y1 = max(0, x1), max(0, y1)
        clamped_x2, clamped_y2 = min(img_w, x2), min(img_h, y2)

        crop = rgb_image[clamped_y1:clamped_y2, clamped_x1:clamped_x2]
        if crop.size == 0: return None

        pad_left, pad_top = max(0, -x1), max(0, -y1)
        pad_right, pad_bottom = max(0, x2 - img_w), max(0, y2 - img_h)

        if any(p>0 for p in (pad_left, pad_right, pad_bottom, pad_top)):
            crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left,
                                pad_right, borderType=cv2.BORDER_REPLICATE)

        if crop.shape[0] > self.output_size:
            interp = cv2.INTER_AREA
        else:
            interp = cv2.INTER_LINEAR
        resized = cv2.resize(crop, (self.output_size, self.output_size), interpolation=interp)

        return resized, (clamped_x1, clamped_y1, clamped_x2, clamped_y2)


    def extract_from_rgb(self, 
            rgb_image: np.ndarray, 
            frame_idx: int | None = None
    ) -> list[FaceCrop] :
        """
            We use the Mediapipe blaze face full range model to crop the images
            and filter out the faces according to thresholds (min face size and min confidence)
            and then we return  the cropped image, bounding_box, confidence and the frame_index 
            as a FaceCrop object
        """
        rgb_contiguous = np.ascontiguousarray(rgb_image, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contiguous)
        result = self.detector.detect(mp_image)
        if not result.detections:
            return []
        
        valid = []
        for det in result.detections:
            score = float(det.categories[0].score)
            box = det.bounding_box
            if score >= self.min_confidence and min(box.width, box.height) >= self.min_face_size:
                valid.append(det)
        valid.sort(key=lambda d: d.bounding_box.width * d.bounding_box.height, reverse=True)
        valid = valid[:self.max_faces]
        
        faces: list[FaceCrop] = []

        for det in valid:
            box = det.bounding_box
            score = float(det.categories[0].score)
            cropped = self._crop_square_face(rgb_contiguous, box.origin_x, box.origin_y, box.width, box.height)
            if cropped is None: continue
            crop_rgb, bbox = cropped
            faces.append(FaceCrop(crop_rgb=crop_rgb, bbox=bbox, confidence=score, frame_idx=frame_idx))
        return faces

    def extract_from_image(self,
                           image_path: str | Path
    ) -> list[FaceCrop] :
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.extract_from_rgb(rgb, frame_idx=None)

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
