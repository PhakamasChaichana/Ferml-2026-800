def macro_metrics(per_class):
    """Unweighted mean across all configured classes, including zero-support classes."""
    return {key: sum(item[key] for item in per_class.values()) / len(per_class)
            for key in ("precision", "recall", "f1")}
