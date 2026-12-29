# FER-2013 Facial Expression Recognition

Training and evaluation code for a five-convolution CNN baseline and an EfficientNet-B0 fine-tuning experiment on the seven-class FER-2013 dataset.

## Weekly work

See the [weekly summaries and supporting material](docs/weekly/README.md) for Work 1, Work 2 and the group presentation.

## Results

Both checkpoints were selected using validation macro F1 and evaluated on the same 3,589-image PrivateTest split. Precision, recall and F1 are macro averages.

| Metric | CNN baseline | EfficientNet-B0 | Change (percentage points) |
| --- | ---: | ---: | ---: |
| Accuracy | 64.34% | 71.13% | +6.80 |
| Precision | 64.34% | 71.09% | +6.74 |
| Recall | 62.99% | 69.99% | +7.00 |
| F1 | 63.54% | 70.44% | +6.90 |
| Best epoch | 62 / 100 | 40 / 100 | |

Changes are calculated from unrounded values. EfficientNet-B0 used ImageNet pretrained weights, a different architecture and a different training recipe. These results do not isolate the effect of each change.

### Reports

- [Baseline metrics](reports/cnn5_fer7/test_metrics.json), [learning curves](reports/cnn5_fer7/training_curves.png), [confusion matrix](reports/cnn5_fer7/confusion_matrix.png)
- [EfficientNet-B0 metrics](reports/efficientnet_b0_fer7/test_metrics.json), [learning curves](reports/efficientnet_b0_fer7/training_curves.png), [confusion matrix](reports/efficientnet_b0_fer7/confusion_matrix.png)
- [Comparison JSON](reports/efficientnet_b0_fer7/comparison.json)

Each report folder also contains the recorded training history and best-epoch summary.

## Project layout

```text
configs/       Shared dataset and training settings
models/        CNN and EfficientNet-B0 definitions and checkpoint loaders
training/      Training, evaluation and shared data/epoch functions
scripts/       Dataset preparation, environment check and plotting
utils/         Transforms, metrics, device and reproducibility helpers
reports/       Recorded metrics, histories and plots
```

Datasets, checkpoints and Python environments are excluded from Git. Supply the dataset locally and train to produce checkpoints.

## Setup

Python 3.12 is recommended. Run commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment.

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS use `source .venv/bin/activate`. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

For a supported NVIDIA CUDA 12.8 environment, install the matching PyTorch wheels first, then the remaining dependencies:

```bash
python -m pip install -r requirements.cuda.txt
python -m pip install -r requirements.txt
```

CUDA availability depends on the GPU and driver. For other platforms, use the appropriate PyTorch installation instructions. EfficientNet's first training run downloads ImageNet weights if they are not already cached.

## Prepare FER-2013

Obtain the FER-2013 dataset separately. The preparation script accepts the original CSV with `emotion`, `pixels` and `Usage` columns, or a ZIP/directory with original split-prefixed image filenames. It preserves `Training`, `PublicTest` and `PrivateTest` as train, validation and test respectively.

```bash
python -m scripts.prepare_fer2013 --source path/to/fer2013.csv
```

The output is `dataset/processed_7class/{train,val,test}/<class>/`. The seven classes are angry, disgust, fear, happy, neutral, sad and surprise. Existing prepared data is not overwritten. Use `--output` to choose another location and pass that location with `--data-dir` to the training and evaluation commands.

Check the environment and prepared data without training:

```bash
python -m scripts.check_environment
```

## Train and evaluate

### CNN baseline

```bash
python -m training.train
python -m training.evaluate
```

The baseline uses five convolution blocks, Adam, cross-entropy, batch size 32 and 100 epochs. The best checkpoint is selected by validation macro F1.

### EfficientNet-B0

```bash
python -m training.train_efficientnet
python -m training.evaluate_efficientnet
```

EfficientNet-B0 starts from ImageNet weights. The first five epochs train the classifier with the feature extractor frozen. The remaining epochs fine-tune the full network with AdamW and cosine learning-rate decay. Training uses horizontal flips, small rotations and translations. Images are converted to three channels and resized to 224 × 224 with ImageNet normalization.

Both runs default to 100 epochs and batch size 32. Use `--help` for options. `--device cpu` selects CPU and `--workers 0` can be useful on Windows. To preserve a previous training run, choose a new output directory:

```bash
python -m training.train_efficientnet --output checkpoints/efficientnet_run2
python -m training.evaluate_efficientnet --checkpoint checkpoints/efficientnet_run2/best_model.pth
```

The baseline saves checkpoints and history under `checkpoints/cnn5_fer7/` and reports under `reports/cnn5_fer7/`. EfficientNet saves its checkpoint, history and reports under `checkpoints/efficientnet_b0_fer7/` by default. Evaluation uses PrivateTest after checkpoint selection. If the baseline report is present, EfficientNet evaluation also writes a comparison JSON.
