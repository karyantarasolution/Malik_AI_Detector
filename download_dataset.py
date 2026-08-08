"""
Script to download CIFAKE dataset and create a 10K subset.
Run this script first before training.
"""

import os
import sys
import shutil
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def download_and_subset():
    """Download CIFAKE from Kaggle and create 10K subset."""

    dataset_dir = PROJECT_ROOT / "datasets"
    subset_dir = dataset_dir / "cifake"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Check if subset already exists
    if (subset_dir / "train" / "FAKE").exists():
        fake_count = len(list((subset_dir / "train" / "FAKE").glob("*")))
        real_count = len(list((subset_dir / "train" / "REAL").glob("*")))
        if fake_count > 0 and real_count > 0:
            print(f"Dataset already exists: {fake_count} FAKE, {real_count} REAL (train)")
            return subset_dir

    # Step 1: Download from Kaggle
    print("=" * 60)
    print("DOWNLOADING CIFAKE DATASET FROM KAGGLE")
    print("=" * 60)

    try:
        import kagglehub
        downloaded_path = kagglehub.dataset_download(
            "birdy654/cifake-real-and-ai-generated-synthetic-images"
        )
        downloaded_path = Path(downloaded_path)
        print(f"Downloaded to: {downloaded_path}")
    except Exception as exc:
        print(f"Download failed: {exc}")
        print("\nPlease ensure you have Kaggle credentials set up.")
        print("Run: pip install kagglehub")
        print("Then set KAGGLE_USERNAME and KAGGLE_KEY environment variables")
        print("Or create ~/.kaggle/kaggle.json with your API token")
        sys.exit(1)

    # Step 2: Find the actual data directory
    # kagglehub may download to various structures
    source_dir = None
    for candidate in [
        downloaded_path,
        downloaded_path / "dataset",
        downloaded_path / "cifake-real-and-ai-generated-synthetic-images",
    ]:
        if (candidate / "train" / "FAKE").exists():
            source_dir = candidate
            break

    if source_dir is None:
        # Search recursively
        print(f"Searching for dataset structure in {downloaded_path}...")
        for root, dirs, files in os.walk(downloaded_path):
            root_path = Path(root)
            if (root_path / "train" / "FAKE").exists():
                source_dir = root_path
                break

    if source_dir is None:
        print(f"ERROR: Could not find train/FAKE directory in {downloaded_path}")
        print("Directory contents:")
        for item in downloaded_path.rglob("*"):
            if item.is_dir():
                print(f"  [DIR] {item.relative_to(downloaded_path)}")
        sys.exit(1)

    print(f"Source data found at: {source_dir}")

    # Count source images
    for split in ["train", "test"]:
        for label in ["FAKE", "REAL"]:
            p = source_dir / split / label
            if p.exists():
                count = len(list(p.glob("*.jpg")) + list(p.glob("*.png")))
                print(f"  {split}/{label}: {count} images")

    # Step 3: Create 10K subset (5K FAKE + 5K REAL)
    print("\n" + "=" * 60)
    print("CREATING 10K SUBSET")
    print("=" * 60)

    random.seed(42)

    # Train: 4000 FAKE + 4000 REAL = 8000
    # Test:  1000 FAKE + 1000 REAL = 2000
    # Total: 10000
    splits = {
        "train": 4000,  # per class
        "test": 1000,   # per class
    }

    for split, per_class in splits.items():
        for label in ["FAKE", "REAL"]:
            source_label = source_dir / split / label
            target_label = subset_dir / split / label
            target_label.mkdir(parents=True, exist_ok=True)

            if not source_label.exists():
                print(f"  WARNING: {source_label} not found, skipping")
                continue

            images = sorted(
                list(source_label.glob("*.jpg")) + list(source_label.glob("*.png"))
            )

            if len(images) < per_class:
                selected = images
                print(f"  WARNING: Only {len(images)} images available for {split}/{label}")
            else:
                selected = random.sample(images, per_class)

            for img_path in selected:
                shutil.copy2(img_path, target_label / img_path.name)

            print(f"  {split}/{label}: copied {len(selected)} images")

    print(f"\nSubset created at: {subset_dir}")
    print(f"Total: {sum(splits.values()) * 2} images")
    return subset_dir


if __name__ == "__main__":
    result = download_and_subset()
    print(f"\nDataset ready at: {result}")
