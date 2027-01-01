# CUB-200 Multitask U-Net

Bird segmentation and species classification with a single PyTorch model, trained from scratch on [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/).

## Contents

- [Description](#description)
- [Features](#features)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)
- [Acknowledgements](#acknowledgements)

## Description

Given one photo of a bird, the model returns two outputs:

1. **Segmentation:** a mask of the pixels that belong to the bird.
2. **Classification:** which of 200 species the bird is.

Both outputs share one encoder and are trained together. The project compares a Base U-Net with an Attention U-Net, then swaps in three well-known encoders under the same training setup. No pretrained weights are used.

This is a course project for CSE428. All of the code is in one notebook, [`notebooks/CSE428_Project.ipynb`](notebooks/CSE428_Project.ipynb), which also contains the saved outputs and figures.

## Features

- **Two tasks, one model:** a U-Net decoder for the mask and a small classifier on the bottleneck.
- **Five trained models:** Base U-Net, Attention U-Net, and U-Nets with MobileNetV2, DenseNet-121 and EfficientNet-B0 encoders.
- **Recorded experiments:** contrast enhancement, optimizer and learning rate, decoder, and encoder comparisons, with one JSON file per run.
- **Resumable training:** a checkpoint is saved after every epoch, so training can span several Kaggle sessions.
- **Evaluation:** mIoU, Dice, top-1, top-5, macro precision, recall and F1, confusion matrices, and failure cases.
- **Demo mode:** predictions on dataset images or your own photos, without training. A CPU is enough.

## Results

Scores on the official test set of 5,794 images. Each model was trained once, for 30 epochs, from random weights.

| Model | mIoU | Dice | Top-1 | Top-5 | Macro F1 | Parameters |
|---|---|---|---|---|---|---|
| Base U-Net | 0.870 | 0.925 | 72.8% | 89.7% | 0.728 | 31.2 M |
| **Attention U-Net** | **0.872** | **0.926** | **73.2%** | **90.0%** | **0.732** | 32.3 M |
| DenseNet-121 encoder | 0.863 | 0.921 | 62.9% | 84.9% | 0.625 | 11.1 M |
| EfficientNet-B0 encoder | 0.861 | 0.921 | 61.4% | 83.7% | 0.614 | 8.0 M |
| MobileNetV2 encoder | 0.852 | 0.915 | 57.2% | 81.5% | 0.570 | 6.2 M |

- The two U-Nets are practically equal. With one run each, a gap this small could be chance.
- The notebook uses the **Base U-Net** as its final model because it had the highest validation score (0.8205 against 0.8193).
- Most mistakes are between similar species, such as Elegant Tern and Caspian Tern.

Full numbers are in [`results/test_results.csv`](results/test_results.csv).

## Installation

### Requirements

- Python 3.12 (the version tested locally)
- Git, and a few GB of free disk space: the repository includes the dataset, so the clone downloads about 2.3 GB
- For training, a CUDA GPU. The reported models were trained on a Kaggle T4

### Steps

1. Clone the repository:

   ```bash
   git clone https://github.com/AshvinAA/cub200-multitask-unet.git
   cd cub200-multitask-unet
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv

   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1

   # Linux or macOS
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   On Windows this installs the CPU version of PyTorch, which is enough for the demo. To train on a local GPU, install a CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/).

### Model weights

The trained weights are too large for Git and **are not included in the repository**. The demo needs these files in a `checkpoints/` folder at the repository root:

```
unet_base_raw_sgd_0.1_30ep_best.pt
unet_attention_raw_sgd_0.1_30ep_best.pt
```

Ask for them by [opening an issue](https://github.com/AshvinAA/cub200-multitask-unet/issues), or [train the models yourself](#train-the-models).

## Usage

Open `notebooks/CSE428_Project.ipynb` in VS Code or Jupyter and select the `.venv` environment as the kernel. The paths are relative, so the notebook must run from the `notebooks/` folder.

Two settings in section 2.2 control what it does:

| Setting | Default | Effect when `True` |
|---|---|---|
| `DEMO_ONLY` | `False` | Skips training and testing, and loads the saved models |
| `SMOKE_TEST` | `False` | Runs the experiments on 16 training and 16 validation photos for 1–2 epochs, to catch errors. Writes to `smoke/` |

### Run the demo

1. Put the [model weights](#model-weights) in `checkpoints/`.
2. Set `DEMO_ONLY = True` in section 2.2.
3. Run all cells. This takes under a minute on a laptop CPU.

To run it from the command line instead, do steps 1 and 2, then:

```bash
jupyter nbconvert --to notebook --execute notebooks/CSE428_Project.ipynb --output demo_run.ipynb
```

The result is saved as `notebooks/demo_run.ipynb`.

The last section predicts every photo in [`lab_images/`](lab_images) with both U-Nets. Add your own photos to that folder to include them.

### Predict a single image

After running the notebook, call either function in a new cell:

```python
# Dataset image, by its row number (0 to 11787)
predict(100)

# Any image file
predict_file("../lab_images/web_Cardinal.jpg")

# Choose the model; the default is the one with the best validation score
predict(100, "Attention U-Net")
```

Each call shows the original image, the true mask and the predicted mask, then prints the five most likely species:

```
Model: Base U-Net
  Cardinal - 98.3%
  Vermilion Flycatcher - 0.7%
  Kentucky Warbler - 0.1%
  Summer Tanager - 0.1%
  Painted Bunting - 0.0%
```

IoU is shown as `N/A` for photos that have no true mask.

### Train the models

All experiments together took about 14 hours on a Kaggle T4, so plan for more than one session.

1. Upload `data/CUB_200_2011/`, `data/segmentations/` and `splits/` as a Kaggle Dataset, keeping the folder names.
2. Import `notebooks/CSE428_Project.ipynb` into Kaggle, attach the dataset and choose the **GPU T4** accelerator.
3. Keep `DEMO_ONLY = False` and run all cells. Training stops by itself before the session limit (`max_hours = 11`).
4. To continue, attach the previous session's output as an input and run the notebook again. Finished runs are skipped and an unfinished run resumes.

> **Note:** the short runs are skipped if their JSON file exists in `results/`, and this repository includes those files. The five final models are skipped only if their weights are in `checkpoints/` too. To repeat every run, first move the JSON files out of `results/`. On Kaggle, leave `results/` out of the uploaded dataset.

## How it works

```
photo (3x256x256) --> encoder --> bottleneck --> decoder ----> mask (256x256)
                         |            |             ^
                         |            +--> classifier --> 200 species scores
                         +------ skip connections --+
```

In the Attention U-Net, each skip connection passes through an attention gate that can reduce less useful regions. Everything else matches the Base U-Net.

| Step | Choice |
|---|---|
| Split | 5,394 train, 600 validation (3 per species), 5,794 test (official) |
| Input | 256×256, aspect ratio kept, padded with zeros |
| Masks | Pixels with a value of 128 or more count as bird |
| Augmentation | Training only, 3 versions per photo each epoch: flip, rotation, shift, zoom, small colour changes, hidden square |
| Loss | BCE + Dice for the mask, plus cross-entropy with label smoothing of 0.1 |
| Optimizer | SGD with momentum, warmup, then cosine decay |
| Model selection | Highest average of validation IoU and top-1 accuracy |

The settings were chosen in stages, using only the validation set:

| Stage | Question | Outcome |
|---|---|---|
| A | Does contrast enhancement help? | No. Raw photos scored slightly higher than CLAHE and histogram equalisation |
| B | Which optimizer and learning rate? | SGD at 0.03, out of 8 combinations with AdamW and SGD |
| C | Base or Attention U-Net? | Practically equal, both trained at a learning rate of 0.1 |
| D | Which alternative encoder? | DenseNet-121 |

## Project structure

```
notebooks/
  CSE428_Project.ipynb   the project: data, models, training, results, demo
archive/
  cub200-multitask-kaggle.ipynb   older Kaggle run with two extra experiments
data/                    CUB-200-2011 images, labels and segmentation masks
splits/split.csv         train, validation and test split by image id
results/                 one JSON file per run, plus test_results.csv
lab_images/              sample photos for the demo
checkpoints/             model weights (not in Git)
requirements.txt         Python dependencies
```

The archived notebook is the only record of two extra DenseNet-121 runs: one with attention gates (test mIoU 0.862, top-1 61.9%) and one with automatically learned loss weights (test mIoU 0.886, top-1 38.1%). The second has the best masks of all the runs, but far worse classification.

## Limitations

- **Single runs:** each model was trained once, so small differences between scores are not conclusive.
- **Encoder comparison:** the U-Nets used a different learning rate and batch size (8 instead of 16) from the other three encoders. Stage D's learning rate was tuned on EfficientNet-B0, which may favour it.
- **Overfitting:** the Base U-Net's class loss ended at 0.98 in training and 1.93 in validation.
- **Scope:** the classifier always picks one of the 200 CUB species, even for other birds or photos without a bird.

## Contributing

Bug reports, questions and improvements are welcome.

1. For larger changes, [open an issue](https://github.com/AshvinAA/cub200-multitask-unet/issues) first to discuss the idea.
2. Fork the repository and create a branch:

   ```bash
   git checkout -b my-change
   ```

3. Make the change. Keep the code short and simple, and explain each step in plain English, as the notebook does.
4. Run the notebook with `SMOKE_TEST = True` to check that every stage still works.
5. Open a pull request that says what changed and why. If it affects the scores, include the new results.

Do not commit model weights or Kaggle credentials. Choose settings using the validation set only, so that the test scores stay fair.

## License

**Code:** this repository does not have a license file yet, so no reuse permission is granted by default. Contact the authors before reusing the code.

**Dataset:** the CUB-200-2011 authors do not own the copyright to the images, and restrict their use to non-commercial research and educational purposes. See the [dataset page](https://www.vision.caltech.edu/datasets/cub_200_2011/).

**Demo photos:** the `web_*` files in `lab_images/` come from Wikimedia Commons and keep their own licenses:

| File | Author | License |
|---|---|---|
| [`web_American_Goldfinch.jpg`](https://commons.wikimedia.org/wiki/File:Carduelis_tristis_-Michigan,_USA_-male-8.jpg) | Rodney Campbell | CC BY 2.0 |
| [`web_Blue_Jay.jpg`](https://commons.wikimedia.org/wiki/File:Blue_jay_in_PP_%2830960%29.jpg) | Rhododendrites | CC BY-SA 4.0 |
| [`web_Cardinal.jpg`](https://commons.wikimedia.org/wiki/File:Male_northern_cardinal_in_Central_Park_%2852612%29.jpg) | Rhododendrites | CC BY-SA 4.0 |
| [`web_Horned_Puffin.jpg`](https://commons.wikimedia.org/wiki/File:Horned_Puffin_%2812980039874%29.jpg) | U.S. Fish & Wildlife Service, Alaska Region | Public domain |
| [`web_Mallard.jpg`](https://commons.wikimedia.org/wiki/File:Anas_platyrhynchos_male_female_quadrat.jpg) | Richard Bartz | CC BY-SA 2.5 |
| [`web_Painted_Bunting.jpg`](https://commons.wikimedia.org/wiki/File:Male_Painted_Bunting_Singing.jpg) | Dakota L. | CC BY 4.0 |

The other two photos in that folder are from CUB-200-2011.

## Contact

- **Questions and bugs:** [GitHub Issues](https://github.com/AshvinAA/cub200-multitask-unet/issues)
- **Maintainer:** [@AshvinAA](https://github.com/AshvinAA)
- **Authors:** Ashvin and SaiBerry22

## Acknowledgements

- **Dataset:** C. Wah, S. Branson, P. Welinder, P. Perona and S. Belongie, *The Caltech-UCSD Birds-200-2011 Dataset*, California Institute of Technology, CNS-TR-2011-001, 2011. Segmentations provided by Ryan Farrell.
- **U-Net:** [Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)
- **Attention U-Net:** [Oktay et al., 2018](https://arxiv.org/abs/1804.03999)
- **Encoders:** [MobileNetV2](https://arxiv.org/abs/1801.04381), [DenseNet](https://arxiv.org/abs/1608.06993) and [EfficientNet](https://arxiv.org/abs/1905.11946), using the torchvision implementations
- **Course material:** the data loading, U-Net blocks and training loop follow the CSE428 lab notebooks
