"""Small CPU-only checks that do not train or download weights."""
import unittest

import torch
from PIL import Image

from configs.config import Config
from models.cnn_model import EmotionNet
from models.efficientnet_model import build_efficientnet, efficient_transform
from training.engine import _compute_metrics
from utils.metrics import macro_metrics
from utils.transforms import val_transform


class TrainingComponentsTest(unittest.TestCase):
    def test_input_transforms(self):
        image = Image.new("L", (48, 48))
        self.assertEqual(tuple(val_transform(image).shape), (1, 48, 48))
        self.assertEqual(tuple(efficient_transform()(image).shape), (3, 224, 224))

    def test_model_outputs(self):
        with torch.inference_mode():
            baseline = EmotionNet().eval()(torch.zeros(1, 1, 48, 48))
            improved = build_efficientnet(pretrained=False).eval()(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(baseline.shape), (1, Config.NUM_CLASSES))
        self.assertEqual(tuple(improved.shape), (1, Config.NUM_CLASSES))

    def test_macro_metrics(self):
        per_class = _compute_metrics(torch.tensor([[3, 1], [1, 3]]), 2)
        self.assertAlmostEqual(macro_metrics(per_class)["f1"], 0.75)


if __name__ == "__main__":
    unittest.main()
