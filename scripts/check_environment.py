"""Verify CUDA, model forward pass and prepared class mapping; no training."""
import json
import torch
from configs.config import Config
from models.cnn_model import EmotionNet
from training.data import load_dataset
from utils.device import get_device
from utils.transforms import val_transform


def main():
    device = get_device(Config.DEVICE)
    report = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    if device.type == "cuda":
        report["compute_capability"] = list(torch.cuda.get_device_capability(0))
    model = EmotionNet().to(device).eval()
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != 16_299_783:
        raise RuntimeError(f"Unexpected trainable parameter count: {parameters}")
    report["trainable_parameters"] = parameters
    with torch.inference_mode():
        output = model(torch.zeros(2, 1, Config.IMAGE_SIZE, Config.IMAGE_SIZE, device=device))
        if output.shape != (2, Config.NUM_CLASSES) or not torch.isfinite(output).all():
            raise RuntimeError("Model forward check failed")
    report["forward_pass"] = True
    report["dataset"] = {}
    for split in ("train", "val", "test"):
        dataset = load_dataset(Config.DATA_DIR / split, val_transform)
        image, label = dataset[0]
        if image.shape != (1, Config.IMAGE_SIZE, Config.IMAGE_SIZE):
            raise RuntimeError(f"Unexpected image shape in {split}: {image.shape}")
        report["dataset"][split] = len(dataset)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
