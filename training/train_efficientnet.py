"""Train the separate EfficientNet-B0 FER-2013 experiment."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from configs.config import Config
from models.efficientnet_model import ARCHITECTURE, PREPROCESSING, build_efficientnet, efficient_transform
from scripts.plot_training import write_training_report
from training.data import load_dataset
from training.engine import train_one_epoch, evaluate
from utils.device import get_device
from utils.metrics import macro_metrics
from utils.seed import seed_everything, seed_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Config.DATA_DIR)
    parser.add_argument("--output", type=Path, default=Config.ROOT / "checkpoints/efficientnet_b0_fer7")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--freeze-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=Config.NUM_WORKERS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=Config.SEED)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.freeze_epochs < args.epochs or args.batch_size < 2 or args.workers < 0:
        parser.error("Require epochs > freeze-epochs >= 0, batch-size >= 2 and workers >= 0.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Choose a new --output to preserve previous runs.")
    if args.output.resolve() == Config.CHECKPOINT_DIR.resolve():
        parser.error("The baseline checkpoint directory is reserved.")
    seed_everything(args.seed)
    device = get_device(args.device)
    train = load_dataset(args.data_dir / "train", efficient_transform(training=True))
    val = load_dataset(args.data_dir / "val", efficient_transform())
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers,
                       pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
    train_loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(args.seed), **loader_args)
    val_loader = DataLoader(val, shuffle=False, **loader_args)
    # ImageNet weights are downloaded by torchvision on the first training run if absent.
    model = build_efficientnet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    history, best_f1, best_epoch = [], -1.0, None
    print(f"EfficientNet-B0 | {device} | train={len(train)} val={len(val)} | epochs={args.epochs}")
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs
        model.features.requires_grad_(not frozen)
        if frozen:
            feature_lr, head_lr = 0.0, 1e-3
        else:
            progress = (epoch - args.freeze_epochs - 1) / max(1, args.epochs - args.freeze_epochs - 1)
            factor = 0.5 * (1 + math.cos(math.pi * progress))
            feature_lr, head_lr = 1e-4 * factor, 3e-4 * factor
        optimizer.param_groups[0]["lr"] = feature_lr
        optimizer.param_groups[1]["lr"] = head_lr
        loss, accuracy = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, frozen_features=frozen)
        vl, va, _, metrics = evaluate(model, val_loader, criterion, device, Config.NUM_CLASSES)
        macro = macro_metrics(metrics)
        row = dict(epoch=epoch, train_loss=loss, train_accuracy=accuracy, val_loss=vl,
                   val_accuracy=va, val_macro_precision=macro["precision"], val_macro_recall=macro["recall"],
                   val_macro_f1=macro["f1"], learning_rate=head_lr, feature_learning_rate=feature_lr)
        history.append(row)
        print(f"Epoch {epoch}/{args.epochs} | train {accuracy:.2f}% | val {va:.2f}% | macro F1 {macro['f1']:.4f}")
        if macro["f1"] > best_f1:
            best_f1, best_epoch = macro["f1"], epoch
            torch.save(dict(architecture=ARCHITECTURE, dataset="FER-2013", class_names=list(Config.CLASS_NAMES),
                            preprocessing=PREPROCESSING, model_state_dict=model.state_dict(), epoch=epoch,
                            metrics=row, seed=args.seed), args.output / "best_model.pth")
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    write_training_report(history, args.output / "reports")
    print(f"Best epoch {best_epoch} | validation macro F1 {best_f1:.4f} | saved to {args.output}")


if __name__ == "__main__":
    main()
