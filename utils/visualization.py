def save_training_curves(history, path):
    """Plot recorded epochs and return the row selected by validation macro-F1."""
    from pathlib import Path
    from configs.config import Config
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        raise ValueError("Training history is empty.")
    best = max(history, key=lambda row: row["val_macro_f1"])
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for axis, train_key, val_key, title, ylabel in (
        (axes[0], "train_accuracy", "val_accuracy", "Accuracy", "Accuracy (%)"),
        (axes[1], "train_loss", "val_loss", "Cross-entropy loss", "Loss"),
    ):
        axis.plot(epochs, [row[train_key] for row in history], label="Train")
        axis.plot(epochs, [row[val_key] for row in history], label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.legend()
    axes[2].plot(epochs, [row["val_macro_f1"] for row in history],
                 color="seagreen", label="Validation macro-F1")
    axes[2].scatter([best["epoch"]], [best["val_macro_f1"]], color="coral", zorder=3)
    axes[2].set(title="Validation macro-F1", xlabel="Epoch", ylabel="F1 (0–1)")
    axes[2].legend()
    for axis in axes:
        axis.axvline(best["epoch"], color="slategray", linestyle="--", alpha=0.7)
        axis.grid(alpha=0.25)
    figure.suptitle(f"FER-2013 CNN | Best checkpoint: epoch {best['epoch']} "
                    f"| Validation macro-F1: {best['val_macro_f1']:.4f}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return best


def save_confusion_matrix(matrix, class_names, path):
    from configs.config import Config  # Initialize the project-local matplotlib cache.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6, 5))
    chart = axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
             xticklabels=class_names, yticklabels=class_names,
             xlabel="Predicted", ylabel="Actual", title="FER-2013 - PrivateTest")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > matrix.max() / 2 else "#17253d")
    figure.colorbar(chart, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
