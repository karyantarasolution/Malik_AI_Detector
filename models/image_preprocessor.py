"""
models/image_preprocessor.py
============================
Image preprocessing pipeline for CNN inference.
Handles loading, resizing, normalization, and augmentation of images.

This module follows the Single Responsibility Principle — it only handles
image transformation, not model logic or file I/O validation.
"""

import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional

try:
    import torch
    from torchvision import transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ImagePreprocessor:
    """Preprocesses images for CNN model input.

    Handles the full pipeline from raw image file to normalized tensor
    ready for CNN inference. Supports both training-time augmentation
    and inference-time preprocessing.

    Attributes:
        target_size: Target (height, width) for resizing.
        mean: Per-channel mean for normalization.
        std: Per-channel standard deviation for normalization.
    """

    # ImageNet-style normalization values (suitable for general CNN tasks)
    DEFAULT_MEAN = (0.5, 0.5, 0.5)
    DEFAULT_STD = (0.5, 0.5, 0.5)

    def __init__(
        self,
        target_size: Tuple[int, int] = (128, 128),
        mean: Tuple[float, ...] = DEFAULT_MEAN,
        std: Tuple[float, ...] = DEFAULT_STD,
    ):
        """Initialize the preprocessor.

        Args:
            target_size: (height, width) to resize images to.
            mean: Per-channel mean for normalization.
            std: Per-channel standard deviation for normalization.
        """
        self.target_size = target_size
        self.mean = mean
        self.std = std

        if TORCH_AVAILABLE:
            self._inference_transform = self._build_inference_transform()
            self._train_transform = self._build_train_transform()
        else:
            self._inference_transform = None
            self._train_transform = None

    def _build_inference_transform(self) -> "transforms.Compose":
        """Build the inference-time transform pipeline.

        Returns:
            A torchvision Compose transform for inference.
        """
        return transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

    def _build_train_transform(self) -> "transforms.Compose":
        """Build the training-time transform pipeline with augmentation.

        Includes random horizontal flip, rotation, and color jitter
        to improve model generalization.

        Returns:
            A torchvision Compose transform for training.
        """
        return transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

    def load_image(self, filepath: str) -> Image.Image:
        """Load an image file and convert to RGB.

        Args:
            filepath: Path to the image file.

        Returns:
            PIL Image in RGB mode.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a valid image.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {filepath}")

        try:
            image = Image.open(path).convert("RGB")
            return image
        except Exception as exc:
            raise ValueError(f"Cannot open image file: {filepath}") from exc

    def preprocess_for_inference(self, filepath: str) -> "torch.Tensor":
        """Full preprocessing pipeline for a single image (inference).

        Loads the image, resizes, converts to tensor, and normalizes.

        Args:
            filepath: Path to the image file.

        Returns:
            A torch Tensor of shape (1, 3, H, W) ready for model input.
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for preprocessing.")

        image = self.load_image(filepath)
        tensor = self._inference_transform(image)
        # Add batch dimension: (3, H, W) -> (1, 3, H, W)
        return tensor.unsqueeze(0)

    def preprocess_for_training(self, filepath: str) -> "torch.Tensor":
        """Preprocessing pipeline with data augmentation (training).

        Args:
            filepath: Path to the image file.

        Returns:
            A torch Tensor of shape (3, H, W) with augmentation applied.
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for preprocessing.")

        image = self.load_image(filepath)
        return self._train_transform(image)

    def preprocess_numpy(self, filepath: str) -> np.ndarray:
        """Preprocess an image to a normalized numpy array (fallback).

        Useful when PyTorch is not available.

        Args:
            filepath: Path to the image file.

        Returns:
            A numpy array of shape (H, W, 3) with values in [0, 1].
        """
        image = self.load_image(filepath)
        image = image.resize(
            (self.target_size[1], self.target_size[0]),
            Image.LANCZOS,
        )
        array = np.array(image, dtype=np.float32) / 255.0
        return array

    def get_inference_transform(self) -> "transforms.Compose":
        """Return the inference transform for use with DataLoader.

        Returns:
            The inference-time transform pipeline.
        """
        if self._inference_transform is None:
            raise RuntimeError("PyTorch is required.")
        return self._inference_transform

    def get_train_transform(self) -> "transforms.Compose":
        """Return the training transform for use with DataLoader.

        Returns:
            The training-time transform pipeline (with augmentation).
        """
        if self._train_transform is None:
            raise RuntimeError("PyTorch is required.")
        return self._train_transform

    @staticmethod
    def validate_image_file(filepath: str, allowed_extensions: set) -> bool:
        """Check if a file has a valid image extension.

        Args:
            filepath: Path to the file.
            allowed_extensions: Set of allowed extensions (e.g., {'jpg', 'png'}).

        Returns:
            True if the file extension is allowed.
        """
        path = Path(filepath)
        extension = path.suffix.lower().lstrip(".")
        return extension in allowed_extensions
