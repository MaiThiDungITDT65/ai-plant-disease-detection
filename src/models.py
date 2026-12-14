"""PyTorch model architectures, stage-freezing logic, and checkpoint loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.config import EXPECTED_NUM_CLASSES

MOBILENET_PRETRAINED_WEIGHTS_ID: str = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"


class CustomTomatoCNN(nn.Module):
    """Lightweight 4-block CNN trained from scratch on 160x160 RGB tomato leaf images."""

    def __init__(self, num_classes: int = EXPECTED_NUM_CLASSES, dropout_p: float = 0.3) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout_p)

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(256, self.num_classes),
        )

    @property
    def gradcam_target_layer_name(self) -> str:
        """Return canonical dotted name of the final convolutional block for Grad-CAM."""
        return "block4"

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional target module for Grad-CAM."""
        return self.block4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        return self.classifier(x)


class MobileNetV3SmallClassifier(nn.Module):
    """Transfer-learning MobileNetV3-Small wrapper with stage-safe BatchNorm handling."""

    def __init__(
        self,
        num_classes: int = EXPECTED_NUM_CLASSES,
        pretrained: bool = True,
        stage: str = "frozen",
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)

        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, self.num_classes)

        self.training_stage: str = "eval"
        self.set_training_stage(stage)

    @property
    def gradcam_target_layer_name(self) -> str:
        """Return canonical dotted name of the final feature block for Grad-CAM."""
        return "backbone.features.12"

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional feature block (features[12]) for Grad-CAM."""
        return self.backbone.features[12]

    def set_training_stage(self, stage: str) -> None:
        """Configure trainable parameters and BatchNorm modes for 'frozen', 'finetune', or 'eval'."""
        normalized = stage.strip().lower()
        if normalized not in {"frozen", "finetune", "eval"}:
            raise ValueError(f"Unsupported MobileNet stage '{stage}'. Expected 'frozen', 'finetune', or 'eval'.")

        self.training_stage = normalized
        if normalized == "frozen":
            for param in self.backbone.features.parameters():
                param.requires_grad = False
            for param in self.backbone.classifier.parameters():
                param.requires_grad = True
            self.train(True)
        elif normalized == "finetune":
            for param in self.backbone.features[:-3].parameters():
                param.requires_grad = False
            for param in self.backbone.features[-3:].parameters():
                param.requires_grad = True
            for param in self.backbone.classifier.parameters():
                param.requires_grad = True
            self.train(True)
        else:
            for param in self.parameters():
                param.requires_grad = False
            self.eval()

    def train(self, mode: bool = True) -> MobileNetV3SmallClassifier:
        """Override train() so frozen backbone BatchNorm layers stay in evaluation mode."""
        super().train(mode)
        if mode:
            if self.training_stage == "frozen":
                self.backbone.features.eval()
            elif self.training_stage == "finetune":
                for block in self.backbone.features[:-3]:
                    block.eval()
        return self

    def get_parameter_groups(
        self,
        backbone_lr: float = 1e-4,
        classifier_lr: float = 3e-4,
    ) -> list[dict[str, Any]]:
        """Return optimizer parameter groups excluding all frozen parameters."""
        classifier_params = [p for p in self.backbone.classifier.parameters() if p.requires_grad]
        if self.training_stage == "frozen":
            return [{"name": "classifier", "params": classifier_params, "lr": float(classifier_lr)}]
        if self.training_stage == "finetune":
            backbone_params = [p for p in self.backbone.features[-3:].parameters() if p.requires_grad]
            return [
                {"name": "backbone_unfrozen", "params": backbone_params, "lr": float(backbone_lr)},
                {"name": "classifier", "params": classifier_params, "lr": float(classifier_lr)},
            ]
        return []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, trainable, and frozen parameter counts for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(total - trainable),
    }


def build_model(
    model_name: str,
    num_classes: int = EXPECTED_NUM_CLASSES,
    pretrained: bool = False,
    stage: str = "scratch",
) -> nn.Module:
    """Factory function constructing CustomTomatoCNN or MobileNetV3SmallClassifier."""
    normalized = model_name.strip().lower()
    if normalized == "custom_cnn":
        return CustomTomatoCNN(num_classes=num_classes)
    if normalized in {"mobilenet_v3_small", "mobilenetv3_small"}:
        effective_stage = "frozen" if stage == "scratch" else stage
        return MobileNetV3SmallClassifier(
            num_classes=num_classes,
            pretrained=pretrained,
            stage=effective_stage,
        )
    raise ValueError(f"Unknown model architecture: {model_name}")


def describe_architecture(model: nn.Module) -> dict[str, Any]:
    """Return structured architecture metadata for checkpoint and documentation records."""
    param_counts = count_parameters(model)
    if isinstance(model, CustomTomatoCNN):
        return {
            "architecture": "custom_cnn",
            "input_shape": [3, 160, 160],
            "output_shape": [model.num_classes],
            "gradcam_target_layer": model.gradcam_target_layer_name,
            "layers": [
                "block1: Conv2d(3->32, 3x3, pad=1, no_bias) + BatchNorm2d(32) + ReLU + MaxPool2d(2)",
                "block2: Conv2d(32->64, 3x3, pad=1, no_bias) + BatchNorm2d(64) + ReLU + MaxPool2d(2)",
                "block3: Conv2d(64->128, 3x3, pad=1, no_bias) + BatchNorm2d(128) + ReLU + MaxPool2d(2)",
                "block4: Conv2d(128->256, 3x3, pad=1, no_bias) + BatchNorm2d(256) + ReLU",
                "pool: AdaptiveAvgPool2d((1, 1))",
                f"classifier: Flatten + Dropout(p={model.dropout_p}) + Linear(256->{model.num_classes})",
            ],
            **param_counts,
        }
    if isinstance(model, MobileNetV3SmallClassifier):
        return {
            "architecture": "mobilenet_v3_small",
            "input_shape": [3, 224, 224],
            "output_shape": [model.num_classes],
            "training_stage": model.training_stage,
            "gradcam_target_layer": model.gradcam_target_layer_name,
            "total_feature_blocks": len(model.backbone.features),
            "unfrozen_feature_blocks": (
                list(range(len(model.backbone.features) - 3, len(model.backbone.features)))
                if model.training_stage == "finetune"
                else []
            ),
            **param_counts,
        }
    return {"architecture": type(model).__name__, **param_counts}


def load_model_from_checkpoint(
    checkpoint_path: Path | str,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct a trained model offline from a portable inference checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    try:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Invalid or unreadable checkpoint file '{ckpt_path}': {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint payload must be a dict, got {type(checkpoint).__name__}")

    required_keys = {"architecture", "model_state_dict", "class_mapping", "input_size"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint missing required metadata keys: {sorted(missing)}")

    architecture = str(checkpoint["architecture"]).strip().lower()
    if architecture not in {"custom_cnn", "mobilenet_v3_small"}:
        raise ValueError(f"Unsupported checkpoint architecture: {architecture}")

    class_mapping = checkpoint["class_mapping"]
    if not isinstance(class_mapping, list) or len(class_mapping) != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"Checkpoint class_mapping must contain {EXPECTED_NUM_CLASSES} entries, "
            f"got {len(class_mapping) if isinstance(class_mapping, list) else type(class_mapping).__name__}"
        )
    indices = [int(item["class_index"]) for item in class_mapping]
    if indices != list(range(EXPECTED_NUM_CLASSES)):
        raise ValueError(f"Checkpoint class_mapping indices must be 0..{EXPECTED_NUM_CLASSES - 1}, got {indices}")

    input_size = int(checkpoint["input_size"])
    if input_size <= 0:
        raise ValueError(f"Invalid checkpoint input_size: {input_size}")

    # Reconstruct strictly offline (pretrained=False) before loading trained weights
    model = build_model(architecture, num_classes=len(class_mapping), pretrained=False, stage="eval")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(map_location)
    model.eval()
    return model, checkpoint
