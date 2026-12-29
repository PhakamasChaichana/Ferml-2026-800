"""Shared FER-2013 training configuration."""
import os
from pathlib import Path


class Config:
    ROOT = Path(__file__).resolve().parents[1]
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    DATA_DIR = ROOT / "dataset" / "processed_7class"
    TRAIN_DIR = DATA_DIR / "train"
    VAL_DIR = DATA_DIR / "val"
    TEST_DIR = DATA_DIR / "test"
    CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    NUM_CLASSES = len(CLASS_NAMES)
    IMAGE_SIZE = 48
    PREPROCESSING = {"image_size": IMAGE_SIZE, "grayscale_channels": 1, "mean": [0.0], "std": [1.0]}
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 0.001
    SEED = 42
    NUM_WORKERS = 2
    DEVICE = os.getenv("EMOTION_DEVICE", "auto")
    CHECKPOINT_DIR = ROOT / "checkpoints" / "cnn5_fer7"
    BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
    REPORT_DIR = ROOT / "reports" / "cnn5_fer7"
