"""
models/setup_art_dataset.py
============================
Organizes the downloaded "Real and Fake AI-Generated Art Images" dataset
into the folder structure expected by train_model.py.

Creates:
    datasets/art_dataset/train/REAL/  (80%)
    datasets/art_dataset/train/FAKE/  (80%)
    datasets/art_dataset/test/REAL/   (20%)
    datasets/art_dataset/test/FAKE/   (20%)
"""

import os
import sys
import shutil
import random
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def setup_dataset():
    """Organize the kagglehub-downloaded dataset for training."""
    
    # Source: where kagglehub downloaded the data
    source_base = Path.home() / ".cache" / "kagglehub" / "datasets" / \
        "doctorstrange420" / "real-and-fake-ai-generated-art-images-dataset" / \
        "versions" / "1" / "Data"
    
    source_real = source_base / "REAL"
    source_fake = source_base / "FAKE"
    
    if not source_real.exists() or not source_fake.exists():
        print(f"[ERROR] Dataset tidak ditemukan di: {source_base}")
        print("   Jalankan download terlebih dahulu.")
        sys.exit(1)
    
    # Target: project datasets folder
    base_dir = Path(__file__).resolve().parent.parent
    dataset_dir = base_dir / "datasets" / "art_dataset"
    
    # Check if already organized
    train_real = dataset_dir / "train" / "REAL"
    train_fake = dataset_dir / "train" / "FAKE"
    if train_real.exists() and train_fake.exists():
        r_count = len(list(train_real.glob("*")))
        f_count = len(list(train_fake.glob("*")))
        if r_count > 100 and f_count > 100:
            print(f"[OK] Dataset sudah terorganisir: {r_count} REAL, {f_count} FAKE (train)")
            return dataset_dir
    
    print("=" * 60)
    print("  Mengorganisir Art Dataset untuk Training")
    print("=" * 60)
    
    # Collect all image paths
    img_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    real_images = sorted([f for f in source_real.iterdir() 
                          if f.is_file() and f.suffix.lower() in img_ext])
    fake_images = sorted([f for f in source_fake.iterdir() 
                          if f.is_file() and f.suffix.lower() in img_ext])
    
    print(f"\n  Gambar REAL ditemukan: {len(real_images)}")
    print(f"  Gambar FAKE ditemukan: {len(fake_images)}")
    
    # Randomize dataset order
    random.seed(42)
    random.shuffle(real_images)
    random.shuffle(fake_images)
    
    # Split 80/20 train/test
    split_real = int(len(real_images) * 0.8)
    split_fake = int(len(fake_images) * 0.8)
    
    splits = {
        ("train", "REAL"): real_images[:split_real],
        ("train", "FAKE"): fake_images[:split_fake],
        ("test", "REAL"): real_images[split_real:],
        ("test", "FAKE"): fake_images[split_fake:],
    }
    
    # Copy files into the project structure
    for (split, label), images in splits.items():
        dest_dir = dataset_dir / split / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n  Menyalin {len(images)} gambar ke {split}/{label}...")
        for i, img_path in enumerate(images):
            dest_path = dest_dir / img_path.name
            if dest_path.exists():
                dest_path = dest_dir / f"{img_path.stem}_{i}{img_path.suffix}"
            shutil.copy2(str(img_path), str(dest_path))
            
            if (i + 1) % 1000 == 0:
                print(f"      ... {i + 1}/{len(images)} selesai")
    
    # Summary
    print("\n" + "=" * 60)
    print("  [OK] DATASET BERHASIL DIORGANISIR!")
    print("=" * 60)
    for (split, label), images in splits.items():
        print(f"  {split}/{label}: {len(images)} gambar")
    total = sum(len(v) for v in splits.values())
    print(f"  Total: {total} gambar")
    print(f"  Lokasi: {dataset_dir}")

    try:
        from config import BaseConfig
        from database.db_manager import DatabaseManager
        from services.report_service import ReportService

        db = DatabaseManager(
            BaseConfig.DB_HOST,
            BaseConfig.DB_USER,
            BaseConfig.DB_PASS,
            BaseConfig.DB_NAME,
        )
        service = ReportService(db)
        name = "Real and Fake AI-Generated Art Images"
        existing = db.fetch_one("SELECT id FROM datasets WHERE name = %s", (name,))
        if existing:
            db.execute(
                "UPDATE datasets SET total_images = %s WHERE name = %s",
                (total, name),
            )
        else:
            service.save_dataset(name, "Kaggle doctorstrange420 art images", total)
        print("  Dataset record saved to database.")
    except Exception as exc:
        print(f"  Warning: could not save dataset record: {exc}")

    return dataset_dir


if __name__ == "__main__":
    result = setup_dataset()
    print(f"\nDataset siap di: {result}")
    print("Jalankan training dengan: python models/train_model.py")
