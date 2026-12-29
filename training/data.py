from pathlib import Path
from torchvision.datasets import ImageFolder
from torch.utils.data import BatchSampler
from configs.config import Config


def load_dataset(path, transform):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset not prepared: {path}. Run python -m scripts.prepare_fer2013 first.")
    dataset = ImageFolder(str(path), transform=transform)
    expected = {name: i for i, name in enumerate(Config.CLASS_NAMES)}
    if dataset.class_to_idx != expected:
        raise ValueError(f"Wrong classes in {path}: {dataset.class_to_idx}; expected {expected}")
    return dataset


class BatchNormBatchSampler(BatchSampler):
    """Merge a final singleton into the previous batch for dense batch normalization."""
    def __iter__(self):
        pending = None
        for batch in super().__iter__():
            if len(batch) == 1 and pending is not None:
                pending.extend(batch)
            else:
                if pending is not None:
                    yield pending
                pending = batch
        if pending is not None:
            yield pending

    def __len__(self):
        count = super().__len__()
        if count > 1 and len(self.sampler) % self.batch_size == 1:
            return count - 1
        return count
