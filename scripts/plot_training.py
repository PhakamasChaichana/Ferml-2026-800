"""Generate training plots and the best-epoch summary from recorded history."""
import argparse
import json
from pathlib import Path

from configs.config import Config
from utils.visualization import save_training_curves


def write_training_report(history, output):
    output = Path(output)
    best = save_training_curves(history, output / "training_curves.png")
    summary = {
        "selection_metric": "val_macro_f1",
        "best_epoch": best["epoch"],
        "epochs_recorded": len(history),
        "validation_macro_f1": best["val_macro_f1"],
        "validation_accuracy_percent": best["val_accuracy"],
        "validation_loss": best["val_loss"],
    }
    (output / "best_epoch.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Config.CHECKPOINT_DIR / "history.json")
    parser.add_argument("--output", type=Path, default=Config.REPORT_DIR)
    args = parser.parse_args()
    history = json.loads(args.history.read_text(encoding="utf-8-sig"))
    summary = write_training_report(history, args.output)
    print(json.dumps(summary, indent=2))
    print(f"Reports saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
