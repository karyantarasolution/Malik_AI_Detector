"""
models/cnn_classifier.py
========================
CNN model architecture and inference wrapper for AI Image Detection.

This module defines:
- ``AIImageDetectorCNN``: The PyTorch neural network architecture.
- ``CNNClassifier``: High-level OOP wrapper for loading, predicting, and
  managing the trained model.

Architecture follows the thesis specification (Convolutional Neural Network)
with BatchNorm and Dropout for better generalization.
"""

from pathlib import Path
from typing import Tuple, Dict, Optional

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

from models.image_preprocessor import ImagePreprocessor


class AIImageDetectorCNN(nn.Module):
    """Convolutional Neural Network for binary image classification.

    Architecture:
        - 4 Convolutional blocks (Conv2D → BatchNorm → ReLU → MaxPool)
        - Adaptive Average Pooling for flexible input sizes
        - 2 Fully Connected layers with Dropout
        - Sigmoid output for binary classification (FAKE vs REAL)

    The network progressively extracts features from 32 → 64 → 128 → 256
    channels, then classifies using dense layers.
    """

    def __init__(self, num_classes: int = 2):
        """Initialize the CNN architecture.

        Args:
            num_classes: Number of output classes (default 2: FAKE, REAL).
        """
        super().__init__()

        # Feature extraction backbone
        self.features = nn.Sequential(
            # Block 1: 3 → 32 channels
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 32 → 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 64 → 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4: 128 → 256 channels
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x: Input tensor of shape (batch, 3, H, W).

        Returns:
            Logits tensor of shape (batch, num_classes).
        """
        x = self.features(x)
        x = self.classifier(x)
        return x


class AIImageDetectorMobileNet(nn.Module):
    """Frozen MobileNetV3-Small backbone with a trainable classification head."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


class CNNClassifier:
    """High-level wrapper for CNN model inference.

    Encapsulates model loading, preprocessing, and prediction into
    a clean interface. Follows the Facade pattern to hide the
    complexity of PyTorch inference.

    Attributes:
        model_path: Path to the saved model weights.
        class_names: List of class labels (e.g., ['FAKE', 'REAL']).
        device: Torch device (cpu or cuda).
    """

    def __init__(
        self,
        model_path: str,
        class_names: list = None,
        image_size: Tuple[int, int] = (128, 128),
    ):
        """Initialize the classifier.

        Args:
            model_path: Path to the trained .pth model file.
            class_names: List of class names. Defaults to ['FAKE', 'REAL'].
            image_size: Input image size (height, width) for the model.
        """
        self.model_path = Path(model_path)
        self.class_names = class_names or ["FAKE", "REAL"]
        self.image_size = image_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Optional[nn.Module] = None
        self.arch: Optional[str] = None
        self._preprocessor = ImagePreprocessor(target_size=image_size)

    def _build_model(self, arch: Optional[str], pretrained: bool = False) -> nn.Module:
        if arch == "mobilenet_v3_small":
            return AIImageDetectorMobileNet(
                num_classes=len(self.class_names),
                pretrained=pretrained,
            )
        return AIImageDetectorCNN(num_classes=len(self.class_names))

    @property
    def is_loaded(self) -> bool:
        """Check if the model has been loaded into memory."""
        return self._model is not None

    def load_model(self) -> None:
        """Load the trained model from disk.

        Raises:
            FileNotFoundError: If the model file does not exist.
            RuntimeError: If the model file is corrupted.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at: {self.model_path}. "
                f"Please run the training script first."
            )

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
        metadata = checkpoint if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else {}
        self.arch = metadata.get("arch", "cnn")
        if metadata.get("class_names"):
            self.class_names = metadata["class_names"]

        self._model = self._build_model(self.arch)
        if metadata:
            self._model.load_state_dict(metadata["model_state_dict"])
        else:
            self._model.load_state_dict(checkpoint)

        if metadata.get("image_size"):
            self.image_size = tuple(metadata["image_size"])
            self._preprocessor = ImagePreprocessor(target_size=self.image_size)

        self._model.to(self.device)
        self._model.eval()

    def predict(self, filepath: str) -> Tuple[str, float]:
        """Predict whether an image is AI-generated or real.

        Args:
            filepath: Path to the image file.

        Returns:
            A tuple of (predicted_class_name, confidence_percentage).
            Example: ('AI Generated Image', 95.32)

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if not self.is_loaded:
            self.load_model()

        # Preprocess the image
        input_tensor = self._preprocessor.preprocess_for_inference(filepath)
        input_tensor = input_tensor.to(self.device)

        # Run inference (no gradient computation needed)
        with torch.no_grad():
            logits = self._model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted_idx = torch.max(probabilities, dim=1)

        predicted_class = self.class_names[predicted_idx.item()]
        confidence_pct = round(confidence.item() * 100, 2)

        # Map internal class names to user-friendly labels
        label_map = {
            "FAKE": "AI Generated Image",
            "REAL": "Real Image",
        }
        display_label = label_map.get(predicted_class, predicted_class)

        return display_label, confidence_pct

    def get_model_info(self) -> Dict:
        """Return metadata about the loaded model.

        Returns:
            Dictionary containing model information.
        """
        info = {
            "model_path": str(self.model_path),
            "model_exists": self.model_path.exists(),
            "is_loaded": self.is_loaded,
            "device": str(self.device),
            "arch": self.arch,
            "class_names": self.class_names,
            "image_size": self.image_size,
        }

        if self.is_loaded and self._model is not None:
            total_params = sum(p.numel() for p in self._model.parameters())
            trainable_params = sum(
                p.numel() for p in self._model.parameters() if p.requires_grad
            )
            info["total_parameters"] = total_params
            info["trainable_parameters"] = trainable_params

        return info

    def get_prediction_details(self, filepath: str) -> Dict:
        """Get detailed prediction results including all class probabilities.

        Args:
            filepath: Path to the image file.

        Returns:
            Dictionary with full prediction details.
        """
        if not self.is_loaded:
            self.load_model()

        input_tensor = self._preprocessor.preprocess_for_inference(filepath)
        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            logits = self._model(input_tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze()

        label_map = {"FAKE": "AI Generated Image", "REAL": "Real Image"}

        class_probs = {}
        for idx, class_name in enumerate(self.class_names):
            display_name = label_map.get(class_name, class_name)
            class_probs[display_name] = round(probabilities[idx].item() * 100, 2)

        predicted_idx = torch.argmax(probabilities).item()
        predicted_class = self.class_names[predicted_idx]

        return {
            "predicted_class": label_map.get(predicted_class, predicted_class),
            "confidence": round(probabilities[predicted_idx].item() * 100, 2),
            "class_probabilities": class_probs,
        }
