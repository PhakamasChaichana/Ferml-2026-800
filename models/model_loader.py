"""Load checkpoints with matching architecture and class metadata."""
from pathlib import Path
import torch
from configs.config import Config
from models.cnn_model import EmotionNet
from utils.device import get_device
from utils.transforms import build_transform


def checkpoint_payload(model, epoch, metrics, seed):
    return {
        "format_version": 2, "architecture": "cnn5_fer7",
        "dataset": "FER-2013", "class_names": list(Config.CLASS_NAMES),
        "class_to_idx": {name: i for i, name in enumerate(Config.CLASS_NAMES)},
        "preprocessing": dict(Config.PREPROCESSING),
        "model_state_dict": model.state_dict(), "epoch": epoch,
        "metrics": metrics, "seed": seed,
    }


def validate_metadata(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 2:
        raise ValueError("Legacy or invalid checkpoint. Train a new FER-2013 model with this project.")
    expected = {name: i for i, name in enumerate(Config.CLASS_NAMES)}
    if checkpoint.get("class_names") != Config.CLASS_NAMES or checkpoint.get("class_to_idx") != expected:
        raise ValueError("Checkpoint class mapping does not match the seven FER-2013 classes.")
    if checkpoint.get("architecture") != "cnn5_fer7" or checkpoint.get("dataset") != "FER-2013":
        raise ValueError("Wrong checkpoint architecture or dataset.")
    if checkpoint.get("preprocessing") != Config.PREPROCESSING:
        raise ValueError("Checkpoint preprocessing does not match this project.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no model weights.")


class EmotionPredictor:
    def __init__(self, checkpoint_path=Config.BEST_MODEL_PATH, device=Config.DEVICE):
        self.device = get_device(device)
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"No trained checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_metadata(checkpoint)
        self.class_names = checkpoint["class_names"]
        self.metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
        self.transform = build_transform(spec=checkpoint["preprocessing"])
        self.model = EmotionNet(num_classes=len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()

    def predict(self, images):
        if not images:
            return []
        batch = torch.stack([self.transform(image) for image in images]).to(self.device)
        with torch.inference_mode():
            return self.model(batch).softmax(1).cpu().numpy()
