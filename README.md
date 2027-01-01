<h1 align="center">CUB-200 Multitask U-Net</h1>

<p align="center">
  <b>Bird segmentation and fine-grained species classification in a single PyTorch model</b>
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://opencv.org/"><img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white"></a>
  <a href="https://scikit-learn.org/"><img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white"></a>
  <a href="notebooks/multitask_unet.ipynb"><img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white"></a>
  <a href="https://docs.astral.sh/ruff/"><img alt="Code style: Ruff" src="https://img.shields.io/badge/Code_style-Ruff-261230?logo=ruff&logoColor=D7FF64"></a>
</p>

<p align="center">
  <a href="https://www.vision.caltech.edu/datasets/cub_200_2011/"><img alt="Dataset: CUB-200-2011" src="https://img.shields.io/badge/Dataset-CUB--200--2011-2E7D32"></a>
  <a href="#results"><img alt="Test mIoU: 0.872" src="https://img.shields.io/badge/Test_mIoU-0.872-1565C0"></a>
  <a href="#results"><img alt="Test top-1: 73.2%" src="https://img.shields.io/badge/Test_top--1-73.2%25-1565C0"></a>
  <a href="#overview"><img alt="Pretrained weights: none" src="https://img.shields.io/badge/Pretrained_weights-none-546E7A"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#contributing">Contributing</a>
</p>

<p align="center">
  <img alt="Input photos, with the predicted mask in red and the predicted species" src="assets/predictions.jpg" width="850">
</p>

<p align="center">
  <sub>Base U-Net predictions on photos from outside the dataset. The predicted mask is in red, with the predicted species and confidence at the top. <a href="examples/CREDITS.md">Photo credits</a></sub>
</p>

---

## Overview

One model outlines the bird in a photo and identifies which of 200 species it is. It is trained from scratch on [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), without pretrained weights.

Segmentation and fine-grained classification share one encoder and are trained together. This repository compares a U-Net with an Attention U-Net, then replaces the encoder with three established networks under the same protocol.

- **Two tasks, one model:** a U-Net decoder for the mask and a lightweight classifier on the bottleneck
- **Five trained models:** Base U-Net, Attention U-Net, and MobileNetV2, DenseNet-121 and EfficientNet-B0 encoders
- **Recorded experiments:** the settings and per-epoch history of every run in the main notebook are saved as JSON
- **Resumable training:** a checkpoint after every epoch, for GPU sessions with a time limit
- **Detailed evaluation:** mIoU, Dice, top-1, top-5, macro precision, recall and F1, confusion matrices and failure cases
- **Inference on any photo:** runs on a CPU

## Results

Official test set of 5,794 images. Each model was trained once, for 30 epochs.

| Model | mIoU | Dice | Top-1 | Top-5 | Macro F1 | Parameters |
|:---|---:|---:|---:|---:|---:|---:|
| Base U-Net | 0.870 | 0.925 | 72.8% | 89.7% | 0.728 | 31.2 M |
| **Attention U-Net** | **0.872** | **0.926** | **73.2%** | **90.0%** | **0.732** | 32.3 M |
| DenseNet-121 encoder | 0.863 | 0.921 | 62.9% | 84.9% | 0.625 | 11.1 M |
| EfficientNet-B0 encoder | 0.861 | 0.921 | 61.4% | 83.7% | 0.614 | 8.0 M |
| MobileNetV2 encoder | 0.852 | 0.915 | 57.2% | 81.5% | 0.570 | 6.2 M |

- The two U-Nets are practically equal. With one run each, a gap this small could be chance.
- The **Base U-Net** is the default model because it had the highest validation score (0.8205 against 0.8193).
- Most mistakes are between similar species, such as Elegant Tern and Caspian Tern.

Full numbers: [`results/test_results.csv`](results/test_results.csv)

## Installation

**Requirements:** Python 3.12 (the tested version) and Git. Training needs a CUDA GPU. The repository includes the dataset, so cloning downloads about 2.3 GB.

```bash
git clone https://github.com/AshvinAA/cub200-multitask-unet.git
cd cub200-multitask-unet
python -m venv .venv
```

Activate the environment and install the dependencies:

```bash
.venv\Scripts\Activate.ps1       # Windows (PowerShell)
source .venv/bin/activate        # Linux and macOS

pip install -r requirements.txt
```

On Windows this installs the CPU version of PyTorch, which is enough for inference. To train on a local GPU, install a CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/).

### Model weights

The trained weights are too large for Git and are not included in the repository. Inference with the two U-Nets needs these files:

```
checkpoints/unet_base_raw_sgd_0.1_30ep_best.pt
checkpoints/unet_attention_raw_sgd_0.1_30ep_best.pt
```

To get them, [open an issue](https://github.com/AshvinAA/cub200-multitask-unet/issues) or [train the models](#training).

## Usage

Everything runs from [`notebooks/multitask_unet.ipynb`](notebooks/multitask_unet.ipynb). Open it in VS Code or Jupyter with the `.venv` environment as the kernel. Two settings in section 2.2 control what it does:

| Setting | Default | Effect when `True` |
|---|---|---|
| `DEMO_ONLY` | `False` | Skips training and testing, and loads the saved models |
| `SMOKE_TEST` | `False` | Runs every stage on a few photos to catch errors. Writes to `smoke/` |

### Inference

1. Place the [model weights](#model-weights) in `checkpoints/`.
2. Set `DEMO_ONLY = True`.
3. Run all cells, which takes about a minute on a laptop CPU, or use the command line:

   ```bash
   jupyter nbconvert --to notebook --execute notebooks/multitask_unet.ipynb --output predictions.ipynb
   ```

Section 10.1 predicts every photo in [`examples/`](examples) with both U-Nets, including any you add. For a single image, call these functions in a new cell:

```python
predict(100)                                 # dataset image, by row number (0 to 11787)
predict_file("../examples/cardinal.jpg")     # any image file
predict(100, "Attention U-Net")              # choose the model
```

Each call plots the photo, the true mask and the predicted mask, and prints the five most likely species:

```
Model: Base U-Net
  Cardinal - 98.3%
  Vermilion Flycatcher - 0.7%
  Kentucky Warbler - 0.1%
  Summer Tanager - 0.1%
  Painted Bunting - 0.0%
```

IoU is shown as `N/A` for photos without a true mask.

### Training

The experiments in the main notebook took about 14 hours on a Kaggle T4, split over several sessions.

1. Upload `data/CUB_200_2011/`, `data/segmentations/` and `splits/` as a Kaggle Dataset, keeping the folder names.
2. Import `notebooks/multitask_unet.ipynb` into Kaggle, attach the dataset and select the **GPU T4** accelerator.
3. Keep `DEMO_ONLY = False` and run all cells. Training stops before the session limit (`max_hours = 11`).
4. To continue, attach the output of the previous session and run the notebook again. Finished runs are skipped and an unfinished run resumes.

> [!NOTE]
> Short runs are skipped if their JSON file exists in `results/`, which is the case in this repository. Final models are skipped only if their weights are also in `checkpoints/`. To repeat every run, first move the JSON files out of `results/`.

## Architecture

```mermaid
flowchart LR
    A["Photo<br/>3 × 256 × 256"] --> B["Encoder"]
    B --> C["Bottleneck"]
    C --> D["Decoder"]
    B -. "4 skip connections" .-> D
    D --> E["Mask<br/>256 × 256"]
    C --> F["Classifier"]
    F --> G["200 species scores"]

    classDef io fill:#ECEFF1,stroke:#546E7A,color:#263238
    classDef shared fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef seg fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    classDef cls fill:#FFF3E0,stroke:#EF6C00,color:#BF360C
    class A io
    class B,C shared
    class D,E seg
    class F,G cls
```

Blue is the shared encoder, green the segmentation branch and orange the classification branch.

In the Attention U-Net, each skip connection passes through an attention gate that can suppress less relevant regions. Everything else matches the Base U-Net.

| Component | Choice |
|---|---|
| Data split | 5,394 train, 600 validation (3 per species), 5,794 test (official) |
| Input | 256×256, aspect ratio kept, padded with zeros |
| Augmentation | 3 versions per photo each epoch: flip, rotation, shift, zoom, small colour changes, hidden square |
| Loss | BCE + Dice for the mask, plus cross-entropy with label smoothing of 0.1 |
| Optimizer | SGD with momentum, one warmup epoch, then cosine decay |
| Model selection | Highest average of validation IoU and top-1 accuracy |

## Experiments

Settings were chosen in stages, using only the validation set:

| Stage | Question | Outcome |
|:---:|:---|:---|
| A | Does contrast enhancement help? | No. Raw photos scored slightly higher than CLAHE and histogram equalisation |
| B | Which optimizer and learning rate? | SGD at 0.03, out of 8 combinations with AdamW and SGD |
| C | Base or Attention U-Net? | Practically equal, both trained at a learning rate of 0.1 |
| D | Which alternative encoder? | DenseNet-121 |

Two further runs are in [`notebooks/extended_experiments.ipynb`](notebooks/extended_experiments.ipynb), both with the DenseNet-121 encoder:

| Stage | Question | Test mIoU | Test top-1 |
|:---:|:---|---:|---:|
| E | Do attention gates help with a stronger encoder? | 0.862 | 61.9% |
| F | Do learned loss weights help? | 0.886 | 38.1% |

Learned loss weights gave the best masks of all the runs, but much weaker classification.

### Limitations

- **Single runs:** small differences between models are not conclusive.
- **Encoder comparison:** the U-Nets used a different learning rate and batch size (8 instead of 16) from the other encoders, whose learning rate was tuned on EfficientNet-B0.
- **Overfitting:** the class loss of the Base U-Net ended at 0.98 in training and 1.93 in validation.
- **Scope:** the classifier always picks one of the 200 species, even for other birds or photos without a bird.

## Repository structure

```
├── notebooks/
│   ├── multitask_unet.ipynb         data, models, training, results and inference
│   └── extended_experiments.ipynb   attention on DenseNet-121, learned loss weights
├── data/                            CUB-200-2011 images, labels and masks
├── splits/                          train, validation and test split
├── results/                         one JSON file per run, and the test scores
├── examples/                        sample photos and their credits
├── assets/                          README images
└── requirements.txt
```

## Contributing

Bug reports, questions and improvements are welcome.

1. For larger changes, [open an issue](https://github.com/AshvinAA/cub200-multitask-unet/issues) first.
2. Fork the repository and create a branch.
3. Keep the code short and readable, and format it with `ruff format --line-length 120`.
4. Run the notebook with `SMOKE_TEST = True`.
5. Open a pull request that says what changed and why. If it affects the scores, include the new results.

Choose settings on the validation set only, and do not commit model weights or credentials.

## License

- **Code:** no license has been added yet, so please contact the authors before reusing it.
- **Dataset:** the use of the CUB-200-2011 images is restricted to non-commercial research and educational purposes. See the [dataset page](https://www.vision.caltech.edu/datasets/cub_200_2011/).
- **Example photos:** see [`examples/CREDITS.md`](examples/CREDITS.md).

## Contact

Created by Ashvin and SaiBerry22. For questions and bug reports, use [GitHub Issues](https://github.com/AshvinAA/cub200-multitask-unet/issues) or contact [@AshvinAA](https://github.com/AshvinAA).

## References

- C. Wah, S. Branson, P. Welinder, P. Perona and S. Belongie. *The Caltech-UCSD Birds-200-2011 Dataset*. California Institute of Technology, CNS-TR-2011-001, 2011. Segmentations by Ryan Farrell.
- O. Ronneberger et al. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015.
- O. Oktay et al. [Attention U-Net: Learning Where to Look for the Pancreas](https://arxiv.org/abs/1804.03999), 2018.
- A. Kendall et al. [Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics](https://arxiv.org/abs/1705.07115), 2018.
- Encoders: [MobileNetV2](https://arxiv.org/abs/1801.04381), [DenseNet](https://arxiv.org/abs/1608.06993) and [EfficientNet](https://arxiv.org/abs/1905.11946), from torchvision.

<p align="right"><a href="#cub-200-multitask-u-net">Back to top</a></p>
