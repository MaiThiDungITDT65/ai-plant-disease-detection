"""Gradient-weighted Class Activation Mapping (Grad-CAM) for CNN explanations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EXPECTED_NUM_CLASSES

GRADCAM_DISCLAIMER_VI: str = (
    "Bản đồ nhiệt Grad-CAM chỉ minh họa những vùng ảnh có ảnh hưởng lớn đến quyết định "
    "của mô hình; đây KHÔNG phải mặt nạ phân vùng tổn thương, giải thích nhân quả, "
    "hay chẩn đoán bệnh học nông nghiệp chuyên nghiệp."
)


@dataclass(slots=True)
class GradCAMResult:
    """Structured Grad-CAM output and verification telemetry."""

    heatmap: np.ndarray
    predicted_class: int
    target_class: int
    logits: np.ndarray
    target_layer_name: str
    activation_shape: tuple[int, ...]
    gradients_finite: bool
    heatmap_finite: bool
    is_nonzero_map: bool
    heatmap_min: float
    heatmap_max: float


class GradCAMExplainer:
    """Genuine Grad-CAM implementation using forward activations and autograd.grad."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module | None = None,
        num_classes: int = EXPECTED_NUM_CLASSES,
    ) -> None:
        self.model = model
        self.num_classes = int(num_classes)
        if target_layer is not None:
            self.target_layer = target_layer
            self.target_layer_name = type(target_layer).__name__
        elif hasattr(model, "get_gradcam_target_layer"):
            self.target_layer = model.get_gradcam_target_layer()
            self.target_layer_name = str(
                getattr(model, "gradcam_target_layer_name", type(self.target_layer).__name__)
            )
        else:
            raise ValueError("Model must expose get_gradcam_target_layer() or receive target_layer explicitly.")

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> GradCAMResult:
        """Compute Grad-CAM heatmap aligned to ``input_tensor`` (shape ``(1, C, H, W)``)."""
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(
                f"GradCAM expects a single-image 4D tensor (1, C, H, W), got {tuple(input_tensor.shape)}"
            )

        if target_class is not None:
            if not (0 <= int(target_class) < self.num_classes):
                raise ValueError(
                    f"Invalid target_class={target_class}; must be in [0, {self.num_classes - 1}]"
                )

        was_training = self.model.training
        self.model.eval()
        captured_activations: list[torch.Tensor] = []

        def _forward_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            captured_activations.append(output)

        handle = self.target_layer.register_forward_hook(_forward_hook)
        try:
            with torch.enable_grad():
                x = input_tensor.detach().clone().requires_grad_(True)
                logits = self.model(x)
                if not captured_activations:
                    raise RuntimeError("Target layer hook did not capture any activations.")
                activations = captured_activations[0]

                if logits.ndim != 2 or logits.shape[1] != self.num_classes:
                    raise ValueError(
                        f"Expected logits shape (1, {self.num_classes}), got {tuple(logits.shape)}"
                    )

                predicted_idx = int(logits.detach().argmax(dim=1).item())
                chosen_idx = predicted_idx if target_class is None else int(target_class)
                target_logit = logits[0, chosen_idx]

                grads = torch.autograd.grad(
                    outputs=target_logit,
                    inputs=activations,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )[0]
        finally:
            handle.remove()
            if was_training:
                self.model.train(True)

        input_h, input_w = int(input_tensor.shape[2]), int(input_tensor.shape[3])
        logits_np = logits.detach().cpu().numpy()[0]

        if grads is None:
            zeros = np.zeros((input_h, input_w), dtype=np.float32)
            return GradCAMResult(
                heatmap=zeros,
                predicted_class=predicted_idx,
                target_class=chosen_idx,
                logits=logits_np,
                target_layer_name=self.target_layer_name,
                activation_shape=tuple(int(d) for d in activations.shape),
                gradients_finite=True,
                heatmap_finite=True,
                is_nonzero_map=False,
                heatmap_min=0.0,
                heatmap_max=0.0,
            )

        grads_finite = bool(torch.isfinite(grads).all().item())
        acts_finite = bool(torch.isfinite(activations).all().item())

        if not (grads_finite and acts_finite):
            zeros = np.zeros((input_h, input_w), dtype=np.float32)
            return GradCAMResult(
                heatmap=zeros,
                predicted_class=predicted_idx,
                target_class=chosen_idx,
                logits=logits_np,
                target_layer_name=self.target_layer_name,
                activation_shape=tuple(int(d) for d in activations.shape),
                gradients_finite=grads_finite,
                heatmap_finite=True,
                is_nonzero_map=False,
                heatmap_min=0.0,
                heatmap_max=0.0,
            )

        # Channel weights via spatial global average pooling of gradients
        weights = grads.detach().mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations.detach()).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_resized = F.interpolate(
            cam,
            size=(input_h, input_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_resized.cpu().numpy().astype(np.float32)
        cam_np = np.nan_to_num(cam_np, nan=0.0, posinf=0.0, neginf=0.0)
        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())

        if cam_max - cam_min <= 1e-12:
            norm_map = np.zeros((input_h, input_w), dtype=np.float32)
            is_nonzero = False
        else:
            norm_map = ((cam_np - cam_min) / (cam_max - cam_min)).astype(np.float32)
            norm_map = np.clip(norm_map, 0.0, 1.0)
            is_nonzero = True

        return GradCAMResult(
            heatmap=norm_map,
            predicted_class=predicted_idx,
            target_class=chosen_idx,
            logits=logits_np,
            target_layer_name=self.target_layer_name,
            activation_shape=tuple(int(d) for d in activations.shape),
            gradients_finite=grads_finite,
            heatmap_finite=bool(np.isfinite(norm_map).all()),
            is_nonzero_map=is_nonzero,
            heatmap_min=float(norm_map.min()),
            heatmap_max=float(norm_map.max()),
        )


def overlay_heatmap_on_rgb(
    rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Render deterministic JET heatmap and alpha-blended RGB overlay matching input dimensions."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8 image, got {rgb_uint8.shape}")
    h, w = rgb_uint8.shape[:2]
    if heatmap.shape != (h, w):
        raise ValueError(f"Heatmap shape {heatmap.shape} does not match RGB image {(h, w)}")

    hm_u8 = np.clip(np.asarray(heatmap, dtype=np.float32) * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr_map = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(bgr_map, cv2.COLOR_BGR2RGB)

    blended = (
        (1.0 - float(alpha)) * rgb_uint8.astype(np.float32)
        + float(alpha) * heatmap_rgb.astype(np.float32)
    )
    overlay_rgb = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return heatmap_rgb, overlay_rgb
