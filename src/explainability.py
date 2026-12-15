import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.models.cnn_detector import CNNDeepfakeDetector
from src.models.vit_detector import ViTDeepfakeDetector


@dataclass
class ExplainabilityResult:
    overlay_rgb: np.ndarray  # HxWx3 uint8 RGB blended heatmap
    heatmap: np.ndarray      # HxW float32 array normalized to [0, 1]
    target_label: str
    model_kind: str


class _BinaryLogitTarget:
    """Target for single-logit binary classifiers (positive = Fake, negative = Real)."""

    def __init__(self, target_is_fake: bool = True) -> None:
        self.target_is_fake = target_is_fake

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        logit = model_output.reshape(-1)[0]
        return logit if self.target_is_fake else -logit


class _HFLogitsWrapper(nn.Module):
    """Wrap HuggingFace classification model so forward(x) returns a raw logits Tensor."""

    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.hf_model = hf_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hf_model(pixel_values=x).logits


def _vit_reshape_transform(tensor: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Convert ViT token activations (B, 1 + H*W, C) into spatial (B, C, H, W)."""
    if isinstance(tensor, tuple):
        tensor = tensor[0]
    tokens = tensor[:, 1:, :]
    grid = math.isqrt(tokens.size(1))
    if grid * grid != tokens.size(1):
        raise ValueError(
            f"Expected square patch grid after dropping CLS token, got {tokens.size(1)} tokens"
        )
    spatial = tokens.reshape(tokens.size(0), grid, grid, tokens.size(2))
    return spatial.permute(0, 3, 1, 2).contiguous()


def _render_overlay(
    crop_rgb: np.ndarray,
    grayscale_cam: np.ndarray,
    image_weight: float = 0.55,
) -> np.ndarray:
    h, w = grayscale_cam.shape[:2]
    rgb = np.array(crop_rgb, dtype=np.uint8, copy=True)
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    rgb_float = rgb.astype(np.float32) / 255.0
    return show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True, image_weight=image_weight)


def explain_cnn_crop(
    crop_rgb: np.ndarray,
    cnn_detector: CNNDeepfakeDetector,
    target_is_fake: bool = True,
    image_weight: float = 0.55,
) -> ExplainabilityResult:
    """Generate Grad-CAM attribution overlay on a face crop for ConvNeXt-Tiny."""
    rgb = np.array(crop_rgb, dtype=np.uint8, copy=True)
    tensor = cnn_detector.transform(rgb)
    input_tensor = tensor.unsqueeze(0).to(cnn_detector.device)
    target_layers = [cnn_detector.model.stages[-1].blocks[-1]]
    targets = [_BinaryLogitTarget(target_is_fake=target_is_fake)]

    with torch.enable_grad():
        with GradCAM(model=cnn_detector.model, target_layers=target_layers) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    overlay = _render_overlay(rgb, grayscale_cam, image_weight=image_weight)
    return ExplainabilityResult(
        overlay_rgb=overlay,
        heatmap=grayscale_cam.astype(np.float32),
        target_label="Fake" if target_is_fake else "Real",
        model_kind="cnn",
    )


def _resolve_hf_vit_target_layer(hf_model: nn.Module) -> nn.Module:
    """Resolve final pre-attention LayerNorm across transformers v4 (encoder.layer) and v5 (layers)."""
    vit_backbone = hf_model.vit
    if hasattr(vit_backbone, "layers"):
        return vit_backbone.layers[-1].layernorm_before
    if hasattr(vit_backbone, "encoder") and hasattr(vit_backbone.encoder, "layer"):
        return vit_backbone.encoder.layer[-1].layernorm_before
    raise AttributeError("Unsupported ViT architecture: could not locate transformer layers")


def explain_vit_crop(
    crop_rgb: np.ndarray,
    vit_detector: ViTDeepfakeDetector,
    target_is_fake: bool = True,
    image_weight: float = 0.55,
) -> ExplainabilityResult:
    """Generate Grad-CAM attribution overlay for fine-tuned timm ViT-Small or legacy HF ViT."""
    rgb = np.array(crop_rgb, dtype=np.uint8, copy=True)

    if getattr(vit_detector, "backend", "hf") == "timm":
        assert vit_detector.transform is not None
        input_tensor = vit_detector.transform(rgb).unsqueeze(0).to(vit_detector.device)
        cam_model = vit_detector.model
        target_layers = [vit_detector.model.blocks[-1].norm1]
        targets = [_BinaryLogitTarget(target_is_fake=target_is_fake)]
    else:
        assert vit_detector.processor is not None
        inputs = vit_detector.processor(images=[rgb], return_tensors="pt")
        input_tensor = inputs["pixel_values"].to(vit_detector.device)
        cam_model = _HFLogitsWrapper(vit_detector.model)
        target_layers = [_resolve_hf_vit_target_layer(vit_detector.model)]
        class_idx = vit_detector.fake_idx if target_is_fake else vit_detector.real_idx
        targets = [ClassifierOutputTarget(class_idx)]

    with torch.enable_grad():
        with GradCAM(
            model=cam_model,
            target_layers=target_layers,
            reshape_transform=_vit_reshape_transform,
        ) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    overlay = _render_overlay(rgb, grayscale_cam, image_weight=image_weight)
    return ExplainabilityResult(
        overlay_rgb=overlay,
        heatmap=grayscale_cam.astype(np.float32),
        target_label="Fake" if target_is_fake else "Real",
        model_kind="vit",
    )


def explain_crop(
    crop_rgb: np.ndarray,
    model_kind: Literal["cnn", "vit"],
    cnn_detector: CNNDeepfakeDetector | None = None,
    vit_detector: ViTDeepfakeDetector | None = None,
    target_is_fake: bool = True,
    image_weight: float = 0.55,
) -> ExplainabilityResult:
    if model_kind == "cnn":
        if cnn_detector is None:
            raise ValueError("cnn_detector is required when model_kind='cnn'")
        return explain_cnn_crop(
            crop_rgb, cnn_detector, target_is_fake=target_is_fake, image_weight=image_weight
        )
    if model_kind == "vit":
        if vit_detector is None:
            raise ValueError("vit_detector is required when model_kind='vit'")
        return explain_vit_crop(
            crop_rgb, vit_detector, target_is_fake=target_is_fake, image_weight=image_weight
        )
    raise ValueError(f"Unsupported model_kind for Grad-CAM: {model_kind}")


if __name__ == "__main__":
    cnn = CNNDeepfakeDetector()
    vit = ViTDeepfakeDetector()
    out_dir = Path("reports/gradcam_samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    for sample in ("scratch/crop_0.jpg", "scratch/crop_1.jpg", "scratch/test_ai.jpg"):
        p = Path(sample)
        if not p.exists():
            continue
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        cnn_cam = explain_cnn_crop(rgb, cnn, target_is_fake=True)
        vit_cam = explain_vit_crop(rgb, vit, target_is_fake=True)
        cv2.imwrite(
            str(out_dir / f"{p.stem}_cnn_cam.jpg"),
            cv2.cvtColor(cnn_cam.overlay_rgb, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(out_dir / f"{p.stem}_vit_cam.jpg"),
            cv2.cvtColor(vit_cam.overlay_rgb, cv2.COLOR_RGB2BGR),
        )
        print(
            f"{p.name} -> CNN cam={cnn_cam.overlay_rgb.shape} "
            f"[{cnn_cam.heatmap.min():.2f}, {cnn_cam.heatmap.max():.2f}] | "
            f"ViT cam={vit_cam.overlay_rgb.shape} "
            f"[{vit_cam.heatmap.min():.2f}, {vit_cam.heatmap.max():.2f}]"
        )
