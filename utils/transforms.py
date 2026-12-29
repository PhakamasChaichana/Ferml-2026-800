from torchvision import transforms
from configs.config import Config

def build_transform(training=False, spec=None):
    spec = spec or Config.PREPROCESSING
    size = spec["image_size"]
    steps = [transforms.Grayscale(num_output_channels=spec["grayscale_channels"]),
             transforms.Resize((size, size))]
    steps += [transforms.ToTensor(), transforms.Normalize(spec["mean"], spec["std"])]
    return transforms.Compose(steps)


train_transform = build_transform(training=True)
val_transform = build_transform()
