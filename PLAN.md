# Project plan: cub200-multitask-unet

One PyTorch model that segments a bird from its background and identifies which of 200 species it is, trained on CUB-200-2011. The project compares U-Net, Attention U-Net and BiFPN decoders, several pretrained encoders, and different training recipes under identical conditions.

The main deliverable is a single notebook, trained on a separate GPU machine.

**Status:** planning. No model code has been written yet.

## Open decisions

| Decision | Why it matters | Working assumption |
|---|---|---|
| GPU, VRAM and OS of the training PC | Sets image size and batch size | 320 px. With about 8 GB or less, use 256 px for every run |
| Faculty approval for pretrained encoders | Stages A, B, D, E and F use them | Approved. If not, rework those stages around the scratch U-Net |
| Fresh repo or keep this one | The dataset makes the git history about 2.25 GB | Not decided. A fresh repo is recommended |

Image size must be settled before stage A and must not change afterwards.

## Requirements

| Area | Required |
|---|---|
| Data | Class distribution, masks thresholded at 128, 3×3 grid of random images with mask overlays |
| Augmentation | Train set only, sensible factor, separate validation set |
| Base U-Net | Segmentation plus a classifier head on the encoder output, trained together |
| Attention U-Net | Same classifier head, trained together again |
| Segmentation metrics | mIoU (required), Dice |
| Classification metrics | Top-1, top-5, macro precision, macro recall, macro F1 |
| Figures | Training and validation loss curves, confusion matrix heatmap |
| Demo | Prediction for any image index, in the required three-panel format |
| Bonus 1 | Compare at least 3 established classifier architectures |
| Bonus 2 | Hyperparameter study: optimizers across learning rates, plus loss weighting |
| Bonus 3 | EfficientDet-style BiFPN decoder |

Marks: demonstration 6%, viva 6%, presentation 2%, attendance 1%. Code must be simple enough to explain line by line.

## Dataset facts

Checked across all 11,788 image and mask pairs:

- Every image has a mask of the same size, and no mask is empty after thresholding.
- Mask files contain only the values 0, 51, 102, 153, 204 and 255. Thresholding at 128 keeps the top three.
- The official split is 5,994 train and 5,794 test, with 29 or 30 training images per class.
- Birds cover about 13% of pixels on average, so the loss includes Dice as well as BCE.
- 8 images are grayscale and 2 masks have an alpha channel. The loader converts images to RGB and masks to single-channel.
- `plt.imread` returns PNGs scaled to 0–1, so thresholding its output at 128 gives empty masks. Load masks as uint8 instead.

## Repository layout

```
notebooks/cub200_multitask.ipynb   main notebook: story, models, training, results, demo
data.py                            Dataset and augmentation only
splits/                            saved train/val/test ids
results/                           one metrics file per run, plus figures
checkpoints/                       not in git
README.md, requirements.txt, .gitignore
```

- **`data.py` is separate** because PyTorch's parallel data loading on Windows fails for dataset classes defined inside a notebook. Everything else stays in the notebook.
- **Each experiment is one named config.** If a finished checkpoint exists, the notebook loads it instead of retraining. Interrupted runs resume.
- **`SMOKE_TEST`** runs every experiment on a few images for one epoch, to expose errors before the long runs.

## Rules shared by every experiment

| Item | Choice |
|---|---|
| Split | 5,394 train / 600 validation / 5,794 test, with exactly 3 validation images per class |
| Input | 320×320, aspect ratio kept, padded |
| Masks | Binarized at ≥128 before resizing, nearest-neighbour interpolation |
| Augmentation | Train only, factor 3: flip, ±15° rotation, scale/crop, brightness, mild colour, small occlusions |
| Loss | (BCE + Dice) + cross-entropy with label smoothing |
| Training | Mixed precision, warmup + cosine schedule, fixed number of epochs |
| Best checkpoint | Highest average of validation mIoU and top-1 |
| Headline mIoU | Bird IoU per image, averaged. Two-class mIoU is also logged |

- All choices are made on the validation set. The test set is used only for the final results table.
- Colour changes stay mild because plumage colour identifies species.
- Bounding boxes are not used for cropping, because demo images will not have them.

## Models

Every model has the same interface: encoder → bottleneck → classifier head, plus a swappable decoder.

**Encoders**
- Full U-Net encoder from scratch, 64 to 1024 channels
- Pretrained MobileNetV2, DenseNet-121, EfficientNet-B0 and ResNet-50

**Classifier head**
- Global average pooling, dropout, then a 200-class linear layer

**Decoders**
- **Base:** standard U-Net skip connections
- **Attention:** an additive attention gate on each skip connection, driven by the coarser decoder features
- **BiFPN:** 64 channels, 2 repeated layers, fast normalized fusion, then upsampling to a full-size mask

## Experiments

Stages run in this order. Preprocessing and optimizer come first because their winners are used in every later run.

| Stage | Runs | Length | Question |
|---|---|---|---|
| A. Preprocessing | Raw RGB, global HE on L, CLAHE on L | 3 short | Does contrast enhancement help? |
| B. Optimizer (Bonus 2) | AdamW and SGD with momentum, 4 learning rates each | 8 short | Which training recipe is best? |
| C. Core, from scratch | Base, Attention | 2 long | How do the two required models compare? |
| D. Backbones (Bonus 1) | 4 pretrained encoders with the Base decoder | 4 full | Which encoder is best? |
| E. Decoders (Bonus 3) | Attention and BiFPN on the best encoder | 2 full | How do Base, Attention and BiFPN compare? |
| F. Loss (Bonus 2) | Kendall uncertainty weighting | 1 full | Does automatic balancing beat fixed weights? |

- **Reused runs:** the Base decoder result for stage E comes from stage D. Stage F is compared with the matching fixed-weight run from D or E.
- **Starting lengths:** short is 5 epochs, full is 15, from scratch is 40. Each epoch covers 3 augmented views of every training image.
- **Total cost:** about 3.9 million training images, or roughly 11 hours at 100 images per second, excluding validation. The notebook measures the real speed before the long runs.
- **Preprocessing:** both enhancement methods work on the LAB lightness channel, so the test compares only global and local enhancement. Per-channel RGB equalization is shown as an illustration of colour distortion.

### Interpreting the results

- With 600 validation images, a top-1 gap under about 2–3 points could be noise. If time allows, stage E is repeated with 3 seeds.
- Attention gates sit in the decoder, so they are expected to affect mIoU more than classification.
- The Kendall total loss can become negative. Compare metrics, not total loss.
- Scratch and pretrained models are reported as separate groups because their training lengths differ.
- ImageNet overlaps with some CUB images, which can flatter pretrained results. The README will say so.

## Notebook sections

1. Overview and final results table
2. Setup, config and seeds
3. Data exploration: class distribution and 3×3 overlay grid
4. Preprocessing comparison, and augmentation preview with aligned masks
5. Models, with shape and parameter checks
6. Losses, metrics and training loop, including a check that the model can overfit 20 images
7. Experiments A–F, each with loss curves and a short conclusion
8. Test results: mIoU, Dice, top-1, top-5, macro precision, macro recall, macro F1 and parameter count
9. 200×200 confusion heatmap, most-confused species pairs and failure cases
10. Demo, which runs from saved checkpoints without training

### Demo format

The default view follows the guidelines: original class, predicted class and IoU above three panels (original image, true mask overlay, predicted mask overlay). Top-5 probabilities are printed below, and a separate predicted mask panel is optional.

- `predict(index)` handles any dataset image.
- `predict_file(path)` handles new images. IoU shows as N/A when there is no true mask.

## Milestones

- [ ] **1. Data:** repo files, `data.py`, notebook sections 2–4. *Done when splits are exact, masks contain only 0 and 1, and overlays line up.*
- [ ] **2. Models:** encoders, decoders, losses, metrics. *Done when every combination outputs the correct shapes.*
- [ ] **3. Training code:** training loop, experiment configs, demo. *Done when the smoke test passes on the training PC.*
- [ ] **4. Training:** stages A–F on the training PC. *Done when all checkpoints and result files are saved.*
- [ ] **5. Write-up:** conclusions, README, viva notes. *Done when the notebook runs top to bottom from saved checkpoints.*

## Publishing

- Provide dataset download instructions instead of storing the images in the repo.
- Leave out the lab notebooks and paper PDFs, and link to the papers.
- Share checkpoints through GitHub Releases. The full U-Net's will exceed GitHub's 100 MB file limit.

## References

- [CUB-200-2011 dataset](https://www.vision.caltech.edu/datasets/cub_200_2011/)
- [U-Net](https://arxiv.org/abs/1505.04597)
- [Attention U-Net](https://arxiv.org/abs/1804.03999)
- [EfficientDet (BiFPN)](https://arxiv.org/abs/1911.09070)
- [EfficientNet](https://arxiv.org/abs/1905.11946)
- [Multi-task uncertainty weighting (Kendall et al.)](https://arxiv.org/abs/1705.07115)
