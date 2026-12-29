"""Train the five-convolution FER-2013 classifier for the requested epochs."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from configs.config import Config
from models.cnn_model import EmotionNet
from models.model_loader import checkpoint_payload
from training.data import BatchNormBatchSampler, load_dataset
from training.engine import train_one_epoch, evaluate
from utils.device import get_device
from utils.metrics import macro_metrics
from utils.seed import seed_everything, seed_worker
from utils.transforms import train_transform, val_transform
from scripts.plot_training import write_training_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Config.DATA_DIR)
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=Config.NUM_WORKERS)
    parser.add_argument("--lr", type=float, default=Config.LEARNING_RATE)
    parser.add_argument("--device", default=Config.DEVICE)
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument("--output", type=Path, default=Config.CHECKPOINT_DIR)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.workers < 0 or args.lr <= 0:
        parser.error("epochs and lr must be positive, batch-size >= 2, workers >= 0")
    if (args.output / "best_model.pth").exists() or (args.output / "history.json").exists():
        parser.error("Run files already exist. Choose a new --output directory.")

    seed_everything(args.seed)
    device = get_device(args.device)
    train = load_dataset(args.data_dir / "train", train_transform)
    val = load_dataset(args.data_dir / "val", val_transform)
    if len(train) < 2:
        parser.error("Training requires at least two samples for batch normalization.")
    generator = torch.Generator().manual_seed(args.seed)
    batches = BatchNormBatchSampler(RandomSampler(train, generator=generator), args.batch_size, False)
    loader_args = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                       worker_init_fn=seed_worker)
    train_loader = DataLoader(train, batch_sampler=batches, **loader_args)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, **loader_args)
    model = EmotionNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | train={len(train)} | val={len(val)} | classes={train.class_to_idx}")
    print("Training all requested epochs; selecting the checkpoint by validation macro-F1.")
    history, best_f1, best_epoch = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc, matrix, metrics = evaluate(model, val_loader, criterion, device, Config.NUM_CLASSES)
        macro = macro_metrics(metrics)
        row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                   val_loss=val_loss, val_accuracy=val_acc, val_macro_precision=macro["precision"],
                   val_macro_recall=macro["recall"], val_macro_f1=macro["f1"],
                   learning_rate=optimizer.param_groups[0]["lr"])
        history.append(row)
        print(f"Epoch {epoch}/{args.epochs} | train {train_acc:.2f}% | val {val_acc:.2f}%"
              f" | precision {macro['precision']:.4f} | recall {macro['recall']:.4f} | F1 {macro['f1']:.4f}")
        if macro["f1"] > best_f1:
            best_f1 = macro["f1"]
            best_epoch = epoch
            torch.save(checkpoint_payload(model, epoch, row, args.seed), args.output / "best_model.pth")
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    report_dir = Config.REPORT_DIR if args.output.resolve() == Config.CHECKPOINT_DIR.resolve() else args.output / "reports"
    write_training_report(history, report_dir)
    print(f"Done. Best checkpoint: epoch {best_epoch}, validation macro-F1 {best_f1:.4f}.")
    print(f"Training plots and best-epoch summary saved to {report_dir}.")
    print("Run python -m training.evaluate next.")


if __name__ == "__main__":
    main()
