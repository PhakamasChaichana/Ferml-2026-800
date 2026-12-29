"""Evaluate the selected EfficientNet checkpoint on PrivateTest."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from configs.config import Config
from models.efficientnet_model import EfficientPredictor
from training.data import load_dataset
from training.engine import evaluate
from utils.metrics import macro_metrics
from utils.visualization import save_confusion_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Config.ROOT / "checkpoints/efficientnet_b0_fer7/best_model.pth")
    parser.add_argument("--data-dir", type=Path, default=Config.DATA_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    output = args.output or args.checkpoint.parent / "reports"
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if output.resolve() == Config.REPORT_DIR.resolve() or (output / "test_metrics.json").exists():
        parser.error("Choose a new report directory to preserve existing results.")
    predictor = EfficientPredictor(args.checkpoint, args.device)
    dataset = load_dataset(args.data_dir / "test", predictor.transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    loss, accuracy, matrix, metrics = evaluate(predictor.model, loader, torch.nn.CrossEntropyLoss(),
                                               predictor.device, Config.NUM_CLASSES)
    macro = macro_metrics(metrics)
    report = dict(architecture="efficientnet_b0_fer7", split="PrivateTest", samples=len(dataset),
                  checkpoint_epoch=predictor.metadata["epoch"], loss=loss, accuracy_percent=accuracy,
                  macro_precision=macro["precision"], macro_recall=macro["recall"], macro_f1=macro["f1"],
                  per_class={name: metrics[i] for i, name in enumerate(predictor.class_names)},
                  class_names=predictor.class_names, confusion_matrix=matrix.tolist())
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_confusion_matrix(matrix.numpy(), predictor.class_names, output / "confusion_matrix.png")
    baseline = Config.REPORT_DIR / "test_metrics.json"
    if baseline.is_file():
        old = json.loads(baseline.read_text(encoding="utf-8"))
        keys = ("accuracy_percent", "macro_precision", "macro_recall", "macro_f1")
        comparison = {k: {"baseline": old[k], "efficientnet_b0": report[k], "difference": report[k] - old[k]} for k in keys}
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Reports saved to {output}")


if __name__ == "__main__":
    main()
