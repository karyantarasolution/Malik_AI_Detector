"""
models/download_dataset.py
==========================
Script to download the CIFAKE dataset from Kaggle.

CIFAKE: Real and AI-Generated Synthetic Images
- 60,000 Real images (from CIFAR-10)
- 60,000 AI-generated images (Stable Diffusion v1.4)
- Image size: 32x32 RGB JPEG

This script downloads a subset for efficient local training.
"""

import os
import sys
import shutil
import zipfile
import random
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def download_cifake_from_kaggle(target_dir: Path) -> Path:
    """Download CIFAKE dataset using kagglehub.

    Args:
        target_dir: Directory to save the dataset.

    Returns:
        Path to the downloaded dataset directory.
    """
    try:
        import kagglehub
        print("Downloading CIFAKE dataset from Kaggle...")
        path = kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")
        print(f"Dataset downloaded to: {path}")
        return Path(path)
    except ImportError:
        print("kagglehub not installed. Trying alternative method...")
        return _download_alternative(target_dir)
    except Exception as exc:
        print(f"Kaggle download failed: {exc}")
        print("Trying alternative method...")
        return _download_alternative(target_dir)


def _download_alternative(target_dir: Path) -> Path:
    """Alternative download using urllib (direct URL or opendatasets).

    Falls back to generating a proper synthetic dataset if download fails.
    """
    try:
        import opendatasets as od
        od.download(
            "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images",
            data_dir=str(target_dir),
        )
        dataset_path = target_dir / "cifake-real-and-ai-generated-synthetic-images"
        if dataset_path.exists():
            return dataset_path
    except Exception:
        pass

    print("\n" + "=" * 60)
    print("AUTOMATIC DOWNLOAD FAILED")
    print("=" * 60)
    print("\nPlease download the CIFAKE dataset manually:")
    print("1. Go to: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images")
    print("2. Click 'Download' (requires Kaggle account)")
    print(f"3. Extract the ZIP to: {target_dir / 'cifake'}")
    print("\nExpected structure:")
    print("  datasets/cifake/")
    print("    train/")
    print("      FAKE/  (images)")
    print("      REAL/  (images)")
    print("    test/")
    print("      FAKE/  (images)")
    print("      REAL/  (images)")
    print("\nAlternatively, generating synthetic dataset for testing...")

    return _generate_synthetic_fallback(target_dir)


def _generate_synthetic_fallback(target_dir: Path) -> Path:
    """Generate a synthetic dataset as fallback when download fails.

    Creates two visually distinct classes:
    - FAKE: images with grid patterns, sharp edges, uniform gradients
    - REAL: images with natural noise, varied textures, organic patterns

    This is NOT a replacement for real data but allows the pipeline to run.
    """
    import numpy as np
    from PIL import Image

    dataset_dir = target_dir / "cifake"
    num_train = 4000  # 2000 per class
    num_test = 1000   # 500 per class

    print(f"Generating synthetic dataset ({num_train + num_test} images)...")

    for split, count_per_class in [("train", num_train // 2), ("test", num_test // 2)]:
        for label in ["FAKE", "REAL"]:
            label_dir = dataset_dir / split / label
            label_dir.mkdir(parents=True, exist_ok=True)

            for i in range(count_per_class):
                if label == "FAKE":
                    # AI-like: smoother gradients, periodic patterns
                    img = _generate_fake_like_image(128, 128)
                else:
                    # Real-like: natural noise, texture variation
                    img = _generate_real_like_image(128, 128)

                img_pil = Image.fromarray(img)
                img_pil.save(label_dir / f"{label.lower()}_{i:05d}.jpg")

        print(f"  {split}: {count_per_class * 2} images generated")

    print(f"Synthetic dataset created at: {dataset_dir}")
    return dataset_dir


def _generate_fake_like_image(h: int, w: int) -> "np.ndarray":
    """Generate an image with AI-like characteristics."""
    import numpy as np

    # Smooth gradient base
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    xx, yy = np.meshgrid(x, y)

    # Random color channels with smooth gradients
    r = (np.sin(xx * np.random.uniform(2, 8) * np.pi + np.random.uniform(0, 2 * np.pi)) * 0.5 + 0.5)
    g = (np.cos(yy * np.random.uniform(2, 8) * np.pi + np.random.uniform(0, 2 * np.pi)) * 0.5 + 0.5)
    b = (np.sin((xx + yy) * np.random.uniform(1, 5) * np.pi) * 0.5 + 0.5)

    img = np.stack([r, g, b], axis=-1)
    # Add very slight noise (AI images tend to be smoother)
    img += np.random.normal(0, 0.02, img.shape)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def _generate_real_like_image(h: int, w: int) -> "np.ndarray":
    """Generate an image with natural photo-like characteristics."""
    import numpy as np

    # Base color
    base = np.random.randint(50, 200, size=3)
    img = np.full((h, w, 3), base, dtype=np.float64)

    # Natural-like texture with gaussian noise
    img += np.random.normal(0, 30, img.shape)

    # Add some random rectangular regions (like objects)
    for _ in range(np.random.randint(2, 6)):
        y1, y2 = sorted(np.random.randint(0, h, size=2))
        x1, x2 = sorted(np.random.randint(0, w, size=2))
        color = np.random.randint(0, 255, size=3)
        img[y1:y2, x1:x2] = color + np.random.normal(0, 15, (y2 - y1, x2 - x1, 3))

    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def create_subset(source_dir: Path, target_dir: Path, subset_size: int = 10000) -> Path:
    """Create a smaller subset from the full CIFAKE dataset.

    Args:
        source_dir: Path to the full dataset.
        target_dir: Path to save the subset.
        subset_size: Total number of images (split equally between classes).

    Returns:
        Path to the subset directory.
    """
    per_class = subset_size // 2
    subset_dir = target_dir / "cifake_subset"

    for split in ["train", "test"]:
        source_split = source_dir / split
        if not source_split.exists():
            # Try alternate structure
            for alt in [source_dir / "dataset" / split, source_dir]:
                if (alt / split).exists():
                    source_split = alt / split
                    break

        split_per_class = int(per_class * (0.8 if split == "train" else 0.2))

        for label in ["FAKE", "REAL"]:
            source_label = source_split / label
            target_label = subset_dir / split / label
            target_label.mkdir(parents=True, exist_ok=True)

            if source_label.exists():
                images = list(source_label.glob("*.jpg")) + list(source_label.glob("*.png"))
                selected = random.sample(images, min(split_per_class, len(images)))

                for img_path in selected:
                    shutil.copy2(img_path, target_label / img_path.name)

                print(f"  {split}/{label}: copied {len(selected)} images")
            else:
                print(f"  WARNING: {source_label} not found")

    print(f"Subset created at: {subset_dir}")
    return subset_dir


def main():
    """Main entry point for dataset download."""
    from config import BaseConfig

    dataset_dir = BaseConfig.DATASET_DIR
    dataset_dir.mkdir(parents=True, exist_ok=True)

    cifake_dir = dataset_dir / "cifake"

    # Check if dataset already exists
    if cifake_dir.exists() and (cifake_dir / "train" / "FAKE").exists():
        train_fake = len(list((cifake_dir / "train" / "FAKE").glob("*")))
        train_real = len(list((cifake_dir / "train" / "REAL").glob("*")))
        print(f"Dataset already exists: {train_fake} FAKE, {train_real} REAL (train)")
        return cifake_dir

    # Try to download
    downloaded_path = download_cifake_from_kaggle(dataset_dir)

    # If we got the full 120K dataset, create a 10K subset
    if downloaded_path != cifake_dir:
        full_train = downloaded_path / "train" / "FAKE"
        if full_train.exists() and len(list(full_train.glob("*"))) > 10000:
            print("\nFull dataset detected. Creating 10K subset...")
            return create_subset(downloaded_path, dataset_dir, subset_size=10000)

    return downloaded_path


if __name__ == "__main__":
    result = main()
    print(f"\nDataset ready at: {result}")
