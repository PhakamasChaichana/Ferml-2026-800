"""Evaluate a trained checkpoint on the untouched official PrivateTest split."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from configs.config import Config
from models.model_loader import EmotionPredictor
from training.data import load_dataset
from training.engine import evaluate
from utils.visualization import save_confusion_matrix
from utils.metrics import macro_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Config.BEST_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=Config.DATA_DIR)
    parser.add_argument("--output", type=Path, default=Config.REPORT_DIR)
    parser.add_argument("--device", default=Config.DEVICE)
    parser.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    predictor = EmotionPredictor(args.checkpoint, args.device)
    dataset = load_dataset(args.data_dir / "test", predictor.transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    loss, accuracy, matrix, metrics = evaluate(
        predictor.model, loader, torch.nn.CrossEntropyLoss(), predictor.device, Config.NUM_CLASSES)
    macro = macro_metrics(metrics)
    try:
        checkpoint_name = args.checkpoint.resolve().relative_to(Config.ROOT).as_posix()
    except ValueError:
        checkpoint_name = args.checkpoint.name
    report = {
        "checkpoint": checkpoint_name, "split": "PrivateTest", "samples": len(dataset),
        "checkpoint_epoch": predictor.metadata["epoch"],
        "checkpoint_validation_metrics": predictor.metadata["metrics"],
        "loss": loss, "accuracy_percent": accuracy,
        "macro_precision": macro["precision"], "macro_recall": macro["recall"],
        "macro_f1": macro["f1"],
        "per_class": {name: metrics[i] for i, name in enumerate(predictor.class_names)},
        "class_names": predictor.class_names, "confusion_matrix": matrix.tolist(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_confusion_matrix(matrix.numpy(), predictor.class_names, args.output / "confusion_matrix.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
