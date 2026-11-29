"""
config.py
=========
Centralized configuration for the AI Image Detector application.
Uses OOP-based configuration classes following the Config pattern.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(_PROJECT_DIR / ".env")


class BaseConfig:
    """Base configuration shared across all environments."""

    # Project paths
    BASE_DIR = _PROJECT_DIR
    DATABASE_DIR = BASE_DIR / "database"
    MODEL_DIR = BASE_DIR / "models"
    DATASET_DIR = BASE_DIR / "datasets"
    UPLOAD_DIR = BASE_DIR / "static" / "uploads"

    # SQLite Database (Legacy / Migration)
    DB_PATH = os.path.join(BASE_DIR, "database", "database.db")
    
    # MySQL Database (Active) — reads from environment variables
    DB_HOST = os.environ.get("DB_HOST", "localhost")
    DB_USER = os.environ.get("DB_USER", "root")
    DB_PASS = os.environ.get("DB_PASS", "root")
    DB_NAME = os.environ.get("DB_NAME", "ai_image_detector_db")
    SCHEMA_PATH = DATABASE_DIR / "schema.sql"

    # Flask
    SECRET_KEY = os.environ.get("SECRET_KEY", "")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    DB_INIT_ON_START = True

    # File upload
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

    # CNN Model
    MODEL_PATH = MODEL_DIR / "cnn_model.pth"
    IMAGE_SIZE = (128, 128)
    MODEL_ARCH = "mobilenet_v3_small"
    NUM_CLASSES = 2
    CLASS_NAMES = ["FAKE", "REAL"]

    # Training hyperparameters
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 20
    VALIDATION_SPLIT = 0.2
    RANDOM_SEED = 42
    MAX_TRAIN_SAMPLES = None
    MAX_VAL_SAMPLES = None
    MAX_TEST_SAMPLES = None


class DevelopmentConfig(BaseConfig):
    """Configuration for local development."""

    DEBUG = True
    TESTING = False


class TestingConfig(BaseConfig):
    """Configuration for testing."""

    DEBUG = False
    TESTING = True
    WTF_CSRF_ENABLED = False
    DB_INIT_ON_START = False
    DB_PATH = BaseConfig.DATABASE_DIR / "test_database.db"
    MODEL_PATH = BaseConfig.MODEL_DIR / "test_cnn_model.pth"


class ProductionConfig(BaseConfig):
    """Configuration for production deployment."""

    DEBUG = False
    TESTING = False
    SESSION_COOKIE_SECURE = True


# Configuration registry
config_map = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(env_name: str = "development") -> type:
    """Retrieve configuration class by environment name.

    Args:
        env_name: One of 'development', 'testing', 'production'.

    Returns:
        The corresponding configuration class.
    """
    return config_map.get(env_name, DevelopmentConfig)
