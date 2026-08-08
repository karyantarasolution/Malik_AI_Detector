"""
download_art_dataset.py
========================
Downloads the "Real and Fake (AI-Generated) Art Images Dataset" from Kaggle
and organizes it into the proper folder structure for CNN training.

Dataset: https://www.kaggle.com/datasets/doctorstrange420/real-and-fake-ai-generated-art-images-dataset

Usage:
    python models/download_art_dataset.py

Prerequisites:
    1. pip install kaggle
    2. Place your kaggle.json in C:\\Users\\<USERNAME>\\.kaggle\\kaggle.json
       (Download from: Kaggle → Settings → API → Create New Token)
"""

import os
import sys
import shutil
import zipfile
import random
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def setup_kaggle_credentials():
    """Check if Kaggle credentials exist and guide user if not."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if not kaggle_json.exists():
        print("=" * 60)
        print("  KAGGLE API TOKEN TIDAK DITEMUKAN!")
        print("=" * 60)
        print()
        print("Untuk mengunduh dataset, Anda perlu Kaggle API Token.")
        print()
        print("Langkah-langkah:")
        print("  1. Buka https://www.kaggle.com")
        print("  2. Login ke akun Anda")
        print("  3. Klik foto profil → Settings")
        print("  4. Scroll ke bagian 'API'")
        print("  5. Klik 'Create New Token'")
        print("  6. File 'kaggle.json' akan ter-download")
        print(f"  7. Pindahkan file tersebut ke: {kaggle_dir}")
        print()
        
        # Check if user wants to enter credentials manually
        try:
            username = input("Atau masukkan Kaggle Username: ").strip()
            key = input("Masukkan Kaggle API Key: ").strip()
            
            if username and key:
                kaggle_dir.mkdir(parents=True, exist_ok=True)
                with open(kaggle_json, "w") as f:
                    import json
                    json.dump({"username": username, "key": key}, f)
                print(f"\n✓ Kredensial disimpan ke {kaggle_json}")
                return True
        except (EOFError, KeyboardInterrupt):
            pass
            
        return False
    
    return True


def download_dataset(target_dir: Path):
    """Download the dataset from Kaggle."""
    print("\n📥 Mengunduh dataset dari Kaggle...")
    print("   Dataset: Real and Fake (AI-Generated) Art Images")
    print("   Ukuran: ~2-3 GB (21,642 gambar)")
    print("   Mohon tunggu, ini bisa memakan waktu beberapa menit...\n")
    
    # Use kaggle API to download
    os.environ["KAGGLE_CONFIG_DIR"] = str(Path.home() / ".kaggle")
    
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    
    # Download to target directory
    target_dir.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(
        "doctorstrange420/real-and-fake-ai-generated-art-images-dataset",
        path=str(target_dir),
        unzip=True
    )
    
    print("✓ Dataset berhasil diunduh!")
    return True


def organize_dataset(download_dir: Path, dataset_dir: Path):
    """
    Organize the downloaded dataset into the proper folder structure:
        datasets/art_dataset/train/REAL/
        datasets/art_dataset/train/FAKE/
        datasets/art_dataset/test/REAL/
        datasets/art_dataset/test/FAKE/
    
    Uses 80/20 split for train/test.
    """
    print("\n📂 Mengorganisir dataset...")
    
    # Find the actual image directories (could be nested)
    real_dir = None
    fake_dir = None
    
    # Search for directories named 'real', 'Real', 'REAL', 'fake', 'Fake', 'FAKE', 'ai', 'AI'
    for root, dirs, files in os.walk(download_dir):
        for d in dirs:
            d_lower = d.lower()
            if d_lower in ("real", "real_images", "real images", "human"):
                real_dir = Path(root) / d
            elif d_lower in ("fake", "fake_images", "fake images", "ai", "ai_generated", 
                           "ai-generated", "ai_images"):
                fake_dir = Path(root) / d
    
    if not real_dir or not fake_dir:
        # Try alternative: look for any folder with images
        print("   ⚠ Struktur folder tidak standar, mencari gambar secara rekursif...")
        all_items = list(download_dir.rglob("*"))
        print(f"   Ditemukan {len(all_items)} item total di folder download")
        
        # List top-level directories for debugging
        top_dirs = [d for d in download_dir.iterdir() if d.is_dir()]
        print(f"   Folder tingkat atas: {[d.name for d in top_dirs]}")
        
        # Check one level deeper
        for td in top_dirs:
            sub_dirs = [d for d in td.iterdir() if d.is_dir()]
            print(f"   └── {td.name}/: {[d.name for d in sub_dirs]}")
            for sd in sub_dirs:
                sd_lower = sd.name.lower()
                if sd_lower in ("real", "real_images", "real images", "human"):
                    real_dir = sd
                elif sd_lower in ("fake", "fake_images", "fake images", "ai", 
                                "ai_generated", "ai-generated", "ai_images"):
                    fake_dir = sd
    
    if not real_dir or not fake_dir:
        print(f"\n❌ Tidak dapat menemukan folder 'Real' dan 'Fake' dalam dataset.")
        print(f"   Silakan periksa isi folder: {download_dir}")
        return False
    
    print(f"   📁 Folder Real ditemukan: {real_dir}")
    print(f"   📁 Folder Fake ditemukan: {fake_dir}")
    
    # Count images
    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    real_images = [f for f in real_dir.iterdir() 
                   if f.is_file() and f.suffix.lower() in img_extensions]
    fake_images = [f for f in fake_dir.iterdir() 
                   if f.is_file() and f.suffix.lower() in img_extensions]
    
    print(f"   🖼 Gambar Real: {len(real_images)}")
    print(f"   🖼 Gambar Fake: {len(fake_images)}")
    
    if len(real_images) == 0 or len(fake_images) == 0:
        print("❌ Tidak ditemukan gambar yang valid!")
        return False
    
    # Create train/test split (80/20)
    random.seed(42)
    random.shuffle(real_images)
    random.shuffle(fake_images)
    
    # Use subset if dataset is very large (limit to 5000 per class for speed)
    MAX_PER_CLASS = 5000
    if len(real_images) > MAX_PER_CLASS:
        print(f"\n   ⚡ Dataset terlalu besar. Menggunakan subset {MAX_PER_CLASS} gambar per kelas")
        print(f"      untuk mempercepat waktu pelatihan...")
        real_images = real_images[:MAX_PER_CLASS]
        fake_images = fake_images[:MAX_PER_CLASS]
    
    split_idx_real = int(len(real_images) * 0.8)
    split_idx_fake = int(len(fake_images) * 0.8)
    
    splits = {
        "train/REAL": real_images[:split_idx_real],
        "train/FAKE": real_images[split_idx_real:] if False else fake_images[:split_idx_fake],  
        "test/REAL": real_images[split_idx_real:],
        "test/FAKE": fake_images[split_idx_fake:],
    }
    
    # Fix: train/FAKE should use fake training images
    splits["train/REAL"] = real_images[:split_idx_real]
    splits["train/FAKE"] = fake_images[:split_idx_fake]
    splits["test/REAL"] = real_images[split_idx_real:]
    splits["test/FAKE"] = fake_images[split_idx_fake:]
    
    # Create directories and copy files
    for split_name, images in splits.items():
        dest_dir = dataset_dir / split_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n   📋 Menyalin {len(images)} gambar ke {split_name}...")
        for i, img_path in enumerate(images):
            dest_path = dest_dir / img_path.name
            # Handle duplicate names
            if dest_path.exists():
                stem = img_path.stem
                suffix = img_path.suffix
                dest_path = dest_dir / f"{stem}_{i}{suffix}"
            shutil.copy2(str(img_path), str(dest_path))
            
            if (i + 1) % 500 == 0:
                print(f"      ... {i + 1}/{len(images)} selesai")
    
    # Print summary
    print("\n" + "=" * 60)
    print("  ✅ DATASET BERHASIL DIORGANISIR!")
    print("=" * 60)
    print(f"\n  📂 Lokasi: {dataset_dir}")
    print(f"  📊 Train Real: {len(splits['train/REAL'])} gambar")
    print(f"  📊 Train Fake: {len(splits['train/FAKE'])} gambar")
    print(f"  📊 Test Real:  {len(splits['test/REAL'])} gambar")
    print(f"  📊 Test Fake:  {len(splits['test/FAKE'])} gambar")
    print(f"  📊 Total:      {sum(len(v) for v in splits.values())} gambar")
    
    return True


def main():
    """Main entry point."""
    # Determine paths
    base_dir = Path(__file__).resolve().parent.parent
    download_dir = base_dir / "datasets" / "_download_temp"
    dataset_dir = base_dir / "datasets" / "art_dataset"
    
    print("=" * 60)
    print("  🎨 AI Art Image Dataset Downloader")
    print("  Real and Fake (AI-Generated) Art Images")
    print("=" * 60)
    
    # Check if dataset already exists
    if dataset_dir.exists() and (dataset_dir / "train" / "REAL").exists():
        real_count = len(list((dataset_dir / "train" / "REAL").iterdir()))
        fake_count = len(list((dataset_dir / "train" / "FAKE").iterdir()))
        if real_count > 0 and fake_count > 0:
            print(f"\n✓ Dataset sudah ada di: {dataset_dir}")
            print(f"  Train Real: {real_count}, Train Fake: {fake_count}")
            response = input("\nApakah ingin mendownload ulang? (y/n): ").strip().lower()
            if response != "y":
                print("Menggunakan dataset yang sudah ada.")
                return
            # Clean up
            shutil.rmtree(dataset_dir)
    
    # Step 1: Setup credentials
    if not setup_kaggle_credentials():
        print("\n❌ Tidak dapat melanjutkan tanpa kredensial Kaggle.")
        print("   Silakan ikuti langkah-langkah di atas untuk membuat API token.")
        sys.exit(1)
    
    # Step 2: Download
    try:
        download_dataset(download_dir)
    except Exception as e:
        print(f"\n❌ Gagal mengunduh dataset: {e}")
        print("\nPastikan:")
        print("  1. Koneksi internet Anda stabil")
        print("  2. Kredensial Kaggle Anda valid")
        print("  3. Anda sudah menerima Terms & Conditions dataset di Kaggle")
        sys.exit(1)
    
    # Step 3: Organize
    success = organize_dataset(download_dir, dataset_dir)
    
    # Step 4: Cleanup temp files
    if success and download_dir.exists():
        print("\n🗑 Membersihkan file temporary...")
        shutil.rmtree(download_dir)
        print("✓ File temporary dihapus.")
    
    if success:
        print("\n" + "=" * 60)
        print("  🚀 SIAP UNTUK TRAINING!")
        print("=" * 60)
        print("\n  Jalankan perintah berikut untuk melatih model:")
        print(f"  python models/train_model.py")
        print()


if __name__ == "__main__":
    main()
