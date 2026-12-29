"""EfficientNet-B0 for seven-class FER-2013 fine-tuning."""
import torch
from torch import nn
from torchvision import models, transforms

from configs.config import Config
from utils.device import get_device

ARCHITECTURE = "efficientnet_b0_fer7"
PREPROCESSING = {"image_size": 224, "channels": 3, "mean": [0.485, 0.456, 0.406],
                 "std": [0.229, 0.224, 0.225]}


def efficient_transform(training=False):
    steps = [transforms.Grayscale(num_output_channels=3)]
    if training:
        steps += [transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
                  transforms.RandomRotation(10),
                  transforms.RandomAffine(degrees=0, translate=(0.05, 0.05))]
    else:
        steps += [transforms.Resize((224, 224))]
    return transforms.Compose(steps + [transforms.ToTensor(),
                                      transforms.Normalize(PREPROCESSING["mean"], PREPROCESSING["std"])])


def build_efficientnet(pretrained=False):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, Config.NUM_CLASSES)
    return model


class EfficientPredictor:
    def __init__(self, checkpoint_path, device="auto"):
        self.device = get_device(device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint.get("architecture") != ARCHITECTURE or
                checkpoint.get("class_names") != Config.CLASS_NAMES or
                checkpoint.get("preprocessing") != PREPROCESSING):
            raise ValueError("Checkpoint does not match EfficientNet-B0 FER-2013.")
        self.metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
        self.class_names = checkpoint["class_names"]
        self.transform = efficient_transform()
        self.model = build_efficientnet().to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
