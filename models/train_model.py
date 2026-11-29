"""
models/train_model.py
=====================
Complete CNN training pipeline for AI Image Detection.

Implements the full SDLC Phase 3 (Implementation) for the ML component:
- Dataset loading with proper train/val/test splits
- Data augmentation via ImagePreprocessor
- Training loop with early stopping
- Evaluation with accuracy, precision, recall, F1-score
- Confusion matrix generation
- Model checkpoint saving

Usage:
    python models/train_model.py
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import BaseConfig
from models.cnn_classifier import AIImageDetectorCNN, AIImageDetectorMobileNet
from models.image_preprocessor import ImagePreprocessor


class ModelTrainer:
    """Orchestrates the full CNN training pipeline.

    Handles dataset loading, model training, evaluation, and saving.
    Follows the Single Responsibility Principle — this class only
    manages the training lifecycle, not the model architecture.

    Attributes:
        config: Configuration object with hyperparameters.
        device: Torch device (cpu or cuda).
        model: The CNN model instance.
        preprocessor: Image preprocessing pipeline.
    """

    def __init__(self, config: type = BaseConfig):
        """Initialize the trainer.

        Args:
            config: Configuration class with training hyperparameters.
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[AIImageDetectorCNN] = None
        self.preprocessor = ImagePreprocessor(target_size=config.IMAGE_SIZE)
        self.training_history: Dict = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        print(f"Device: {self.device}")
        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    def _build_model(self) -> nn.Module:
        arch = getattr(self.config, "MODEL_ARCH", "cnn")
        self.arch = arch
        if arch == "mobilenet_v3_small":
            return AIImageDetectorMobileNet(
                num_classes=self.config.NUM_CLASSES,
                pretrained=True,
            )
        return AIImageDetectorCNN(num_classes=self.config.NUM_CLASSES)

    def _balanced_indices(
        self,
        dataset,
        pool: list,
        limit: Optional[int],
    ) -> list:
        if not limit or limit >= len(pool):
            return list(pool)

        targets = [label for _, label in dataset.samples]
        per_class = max(1, limit // len(dataset.classes))
        selected = []
        for class_index in range(len(dataset.classes)):
            class_indices = [i for i in pool if targets[i] == class_index]
            selected.extend(class_indices[:per_class])

        remainder = limit - len(selected)
        if remainder > 0:
            chosen = set(selected)
            leftovers = [i for i in pool if i not in chosen]
            selected.extend(leftovers[:remainder])

        order = torch.randperm(
            len(selected),
            generator=torch.Generator().manual_seed(self.config.RANDOM_SEED),
        ).tolist()
        return [selected[i] for i in order]

    def _load_dataset(self, dataset_dir: Path) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Load and split dataset into train/val/test DataLoaders.

        Args:
            dataset_dir: Path to the dataset root (with train/ and test/ subdirs).

        Returns:
            Tuple of (train_loader, val_loader, test_loader).
        """
        train_dir = dataset_dir / "train"
        test_dir = dataset_dir / "test"

        if not train_dir.exists():
            raise FileNotFoundError(
                f"Training data not found at: {train_dir}. "
                f"Please run download_dataset.py first."
            )

        # Load training data with augmentation
        train_dataset = datasets.ImageFolder(
            root=str(train_dir),
            transform=self.preprocessor.get_train_transform(),
        )

        # Split training into train + validation
        total = len(train_dataset)
        val_size = int(total * self.config.VALIDATION_SPLIT)
        train_size = total - val_size

        torch.manual_seed(self.config.RANDOM_SEED)
        train_subset, val_subset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )

        train_indices = self._balanced_indices(
            train_dataset,
            train_subset.indices,
            getattr(self.config, "MAX_TRAIN_SAMPLES", None),
        )
        val_indices = self._balanced_indices(
            train_dataset,
            val_subset.indices,
            getattr(self.config, "MAX_VAL_SAMPLES", None),
        )
        train_subset = torch.utils.data.Subset(train_dataset, train_indices)

        # Validation uses inference transform (no augmentation)
        val_dataset_no_aug = datasets.ImageFolder(
            root=str(train_dir),
            transform=self.preprocessor.get_inference_transform(),
        )
        val_subset_no_aug = torch.utils.data.Subset(val_dataset_no_aug, val_indices)

        train_loader = DataLoader(
            train_subset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )

        val_loader = DataLoader(
            val_subset_no_aug,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )

        # Test data (no augmentation)
        test_loader = None
        if test_dir.exists():
            test_dataset = datasets.ImageFolder(
                root=str(test_dir),
                transform=self.preprocessor.get_inference_transform(),
            )
            max_test = getattr(self.config, "MAX_TEST_SAMPLES", None)
            if max_test:
                indices = self._balanced_indices(
                    test_dataset,
                    list(range(len(test_dataset))),
                    max_test,
                )
                test_dataset = torch.utils.data.Subset(test_dataset, indices)
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.config.BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                pin_memory=self.device.type == "cuda",
            )

        print(f"\nDataset loaded:")
        print(f"  Classes: {train_dataset.classes}")
        print(f"  Training samples: {len(train_subset)}")
        print(f"  Validation samples: {len(val_subset_no_aug)}")
        if test_loader:
            print(f"  Test samples: {len(test_loader.dataset)}")

        return train_loader, val_loader, test_loader

    def _train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
    ) -> Tuple[float, float]:
        """Run a single training epoch.

        Args:
            train_loader: DataLoader for training data.
            criterion: Loss function.
            optimizer: Optimizer.

        Returns:
            Tuple of (average_loss, accuracy).
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = running_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    def _validate(
        self, val_loader: DataLoader, criterion: nn.Module
    ) -> Tuple[float, float]:
        """Run validation and return loss and accuracy.

        Args:
            val_loader: DataLoader for validation data.
            criterion: Loss function.

        Returns:
            Tuple of (average_loss, accuracy).
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = running_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    def train(self, dataset_dir: Path) -> Dict:
        """Execute the full training pipeline.

        Args:
            dataset_dir: Path to the dataset root directory.

        Returns:
            Dictionary with training results and metrics.
        """
        print("=" * 60)
        print("STARTING CNN TRAINING PIPELINE")
        print("=" * 60)

        # Load data
        train_loader, val_loader, test_loader = self._load_dataset(dataset_dir)

        # Initialize model
        self.model = self._build_model()
        self.model.to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"\nArchitecture: {self.arch}")
        print(f"Model parameters: {total_params:,} (trainable: {trainable_params:,})")

        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=self.config.LEARNING_RATE,
            weight_decay=1e-4,
        )

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )

        # Early stopping
        best_val_loss = float("inf")
        best_val_acc = 0.0
        patience = 5
        patience_counter = 0
        best_model_state = None

        # Training loop
        print(f"\nTraining for up to {self.config.NUM_EPOCHS} epochs...")
        print("-" * 60)

        start_time = time.time()

        for epoch in range(1, self.config.NUM_EPOCHS + 1):
            epoch_start = time.time()

            # Train
            train_loss, train_acc = self._train_epoch(
                train_loader, criterion, optimizer
            )

            # Validate
            val_loss, val_acc = self._validate(val_loader, criterion)

            # Record history
            self.training_history["train_loss"].append(train_loss)
            self.training_history["train_acc"].append(train_acc)
            self.training_history["val_loss"].append(val_loss)
            self.training_history["val_acc"].append(val_acc)

            epoch_time = time.time() - epoch_start

            print(
                f"Epoch [{epoch:2d}/{self.config.NUM_EPOCHS}]  "
                f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
                f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  "
                f"Time: {epoch_time:.1f}s"
            )

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = {
                    key: value.detach().clone()
                    for key, value in self.model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch} (patience={patience})")
                    break

        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time:.1f}s")
        print(f"Best validation accuracy: {best_val_acc:.4f}")

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        # Evaluate on test set
        test_metrics = {}
        if test_loader is not None:
            print("\n" + "=" * 60)
            print("EVALUATING ON TEST SET")
            print("=" * 60)
            test_metrics = self._evaluate(test_loader)

        # Save model
        self._save_model(test_metrics)

        results = {
            "training_time_seconds": total_time,
            "epochs_trained": len(self.training_history["train_loss"]),
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "test_metrics": test_metrics,
            "history": self.training_history,
        }

        return results

    def _evaluate(self, test_loader: DataLoader) -> Dict:
        """Full evaluation with classification metrics.

        Args:
            test_loader: DataLoader for test data.

        Returns:
            Dictionary with accuracy, precision, recall, f1, confusion matrix.
        """
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average="binary", zero_division=0)
        recall = recall_score(all_labels, all_preds, average="binary", zero_division=0)
        f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])

        print(f"\n  Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print(f"  Precision: {precision:.4f} ({precision * 100:.2f}%)")
        print(f"  Recall:    {recall:.4f} ({recall * 100:.2f}%)")
        print(f"  F1-Score:  {f1:.4f} ({f1 * 100:.2f}%)")
        print(f"\n  Confusion Matrix:")
        print(f"    {cm}")
        report = classification_report(
            all_labels,
            all_preds,
            labels=[0, 1],
            target_names=self.config.CLASS_NAMES,
            zero_division=0,
        )
        print(f"\n{report}")

        return {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm.tolist(),
        }

    def _save_model(self, metrics: Dict) -> None:
        """Save the trained model and metadata.

        Saves both the model state dict and a checkpoint with metadata
        for reproducibility.

        Args:
            metrics: Evaluation metrics to include in the checkpoint.
        """
        model_path = self.config.MODEL_PATH
        model_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "arch": getattr(self, "arch", "cnn"),
            "model_state_dict": self.model.state_dict(),
            "class_names": self.config.CLASS_NAMES,
            "image_size": self.config.IMAGE_SIZE,
            "num_classes": self.config.NUM_CLASSES,
            "metrics": metrics,
            "training_history": self.training_history,
        }

        torch.save(checkpoint, model_path)
        print(f"\nModel saved to: {model_path}")

        # Also save metrics as JSON for easy reading
        metrics_path = model_path.parent / "training_metrics.json"
        metrics_json = {
            "model_path": str(model_path),
            "arch": getattr(self, "arch", "cnn"),
            "image_size": list(self.config.IMAGE_SIZE),
            "class_names": self.config.CLASS_NAMES,
            "epochs_trained": len(self.training_history["train_loss"]),
            "test_metrics": metrics,
            "final_train_loss": self.training_history["train_loss"][-1] if self.training_history["train_loss"] else None,
            "final_train_acc": self.training_history["train_acc"][-1] if self.training_history["train_acc"] else None,
        }

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_json, f, indent=2)
        print(f"Metrics saved to: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(description="Train the CNN image detector")
    parser.add_argument("--epochs", type=int, default=BaseConfig.NUM_EPOCHS)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=BaseConfig.MODEL_PATH)
    parser.add_argument(
        "--arch",
        choices=["cnn", "mobilenet_v3_small"],
        default=BaseConfig.MODEL_ARCH,
    )
    parser.add_argument(
        "--image-size",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
        default=None,
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    args = parser.parse_args()

    overrides = {
        "NUM_EPOCHS": args.epochs,
        "MODEL_PATH": args.model_path,
        "MODEL_ARCH": args.arch,
        "MAX_TRAIN_SAMPLES": args.max_train_samples,
        "MAX_VAL_SAMPLES": args.max_val_samples,
        "MAX_TEST_SAMPLES": args.max_test_samples,
    }
    if args.image_size:
        overrides["IMAGE_SIZE"] = tuple(args.image_size)
    config = type("TrainingConfig", (BaseConfig,), overrides)

    from models.setup_art_dataset import setup_dataset

    print("PHASE 1: Dataset Preparation")
    print("=" * 60)
    dataset_dir = args.dataset_dir or setup_dataset()

    print("\n\nPHASE 2: Model Training")
    print("=" * 60)
    trainer = ModelTrainer(config=config)
    results = trainer.train(dataset_dir)

    print("\n\n" + "=" * 60)
    print("TRAINING COMPLETE — SUMMARY")
    print("=" * 60)
    print(f"  Epochs trained: {results['epochs_trained']}")
    print(f"  Best val accuracy: {results['best_val_acc']:.4f}")
    if results["test_metrics"]:
        tm = results["test_metrics"]
        print(f"  Test Accuracy:  {tm['accuracy']:.4f}")
        print(f"  Test Precision: {tm['precision']:.4f}")
        print(f"  Test Recall:    {tm['recall']:.4f}")
        print(f"  Test F1-Score:  {tm['f1_score']:.4f}")
        try:
            from database.db_manager import DatabaseManager
            from services.report_service import ReportService

            db = DatabaseManager(
                BaseConfig.DB_HOST,
                BaseConfig.DB_USER,
                BaseConfig.DB_PASS,
                BaseConfig.DB_NAME,
            )
            ReportService(db).save_model_metrics(
                f"cnn-{datetime.now():%Y%m%d-%H%M%S}",
                tm["accuracy"],
                tm["precision"],
                tm["recall"],
                tm["f1_score"],
            )
            print("  Metrics saved to database.")
        except Exception as exc:
            print(f"  Warning: could not save metrics to database: {exc}")
    print(f"\nModel saved to: {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
