"""Five-convolution CNN matching the parameter counts in the supplied table."""
import torch.nn as nn

from configs.config import Config


class EmotionNet(nn.Module):
    def __init__(self, num_classes=Config.NUM_CLASSES):
        super().__init__()
        blocks = []
        channels = 1
        for filters in (128, 256, 512, 1024, 1024):
            blocks.extend([
                nn.Conv2d(channels, filters, kernel_size=3, padding=1, bias=True),
                nn.ReLU(),
                nn.BatchNorm2d(filters, eps=1e-3, momentum=0.01),
                nn.MaxPool2d(2, stride=2),
                nn.Dropout(0.25),
            ])
            channels = filters
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.BatchNorm1d(512, eps=1e-3, momentum=0.01), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(),
            nn.BatchNorm1d(256, eps=1e-3, momentum=0.01), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # CrossEntropyLoss consumes logits. Apply softmax for prediction.
        return self.classifier(self.features(x))
