# Project plan: cub200-multitask-unet

One PyTorch model that segments a bird from its background and identifies which of 200 species it is, trained on CUB-200-2011. The project compares U-Net, Attention U-Net and BiFPN decoders, several pretrained encoders, and different training recipes under identical conditions.

The main deliverable is a single notebook, trained on a Kaggle T4 GPU.

**Status:** the data code (Phase 1) and the Base U-Net (start of Phase 2) are in the main notebook. The Attention U-Net and bonus models are kept in `notebooks/phase2_later.ipynb` for later. Nothing has been trained yet.

## Open decisions

| Decision | Why it matters | Working assumption |
|---|---|---|
| Faculty approval for pretrained encoders | Stages A, B, D, E and F use them | Approved. If not, rework those stages around the scratch U-Net |
| Fresh repo or keep this one | The dataset makes the git history about 2.25 GB | Not decided. A fresh repo is recommended |

Settled:

- **Training machine:** Kaggle T4 for every run.
- **Image size:** 256 px for every run. It must not change after stage A starts.

## Training machine: Kaggle T4

All training runs happen on Kaggle. No speeds have been measured there yet. Limits can change, so check them in the notebook settings before relying on them.

- **GPU:** choose T4, not P100. Kaggle's current PyTorch no longer supports the P100. If the option gives two T4s, each run still uses one GPU.
- **Session limit:** reported as 12 hours for GPU sessions. The full set of runs will not fit in one session, so resuming from checkpoints is essential.
- **Weekly GPU quota:** commonly reported as about 30 hours. Turn the GPU off while writing or debugging.
- **Data:** upload the repo's images, masks, CUB text files and `splits/` as one private Kaggle Dataset. This copy's masks are already checked.
- **Paths:** the data, checkpoint and results folders are set in one config cell. Changing that cell is enough to run small tests or the demo on another PC.
- **Checkpoints:** write them to `/kaggle/working` and save the notebook version, then attach that output to the next session to resume.
- **Pretrained weights:** turn internet on in the notebook settings, or attach the weights as a dataset.
- **Consistency:** run every experiment on the T4, and record the PyTorch version with each result. Do not mix in runs from another GPU.

### Speed test before stage A

- Time the scratch Attention U-Net and EfficientNet-B0 + Base, including data loading and CLAHE.
- Time `read_data` and the batch loader separately, since loading runs in the main process.
- Use the default memory layout and leave `cudnn.benchmark` off unless the test shows a clear gain.
- Use the result to estimate total hours, then decide whether anything must be cut.

### Reference: laptop speeds

Measured on an RTX 3060 Laptop (6 GB) with synthetic batches: 256 px, mixed precision, full forward and backward pass. They give a rough sense of cost only and do not predict T4 speed.

| Model | Batch size | Images per second |
|---|---|---|
| Attention U-Net from scratch, 64 to 1024 channels | 8 | 45 |
| MobileNetV2 + Base decoder | 16 | 216 |
| EfficientNet-B0 + Base decoder | 16 | 181 |
| ResNet-50 + Base decoder | 16 | 125 |
| DenseNet-121 + Base decoder | 16 | 116 |

The scratch Attention U-Net used about 2.8 GB at batch 8, so it fits easily in the T4's 16 GB.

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
notebooks/cub200_multitask.ipynb   main notebook: story, data, models, training, results, demo
splits/                            saved train/val/test ids
results/                           one metrics file per run, plus figures
checkpoints/                       not in git
README.md, requirements.txt, .gitignore
```

- **All code is in the notebook,** including the batch loader and augmentation.
- **Code follows the CSE428 lab notebooks** wherever a lab covers the same step: `skimage` for images, `read_data` and `BatchLoader` from Lab 8, and the Lab 8 U-Net blocks, losses and training loop. OpenCV is used only for augmentation, for speed.
- **Each experiment is one named config.** If a finished checkpoint exists, the notebook loads it instead of retraining. Interrupted runs resume.
- **`SMOKE_TEST`** runs every experiment on a few images for one epoch, to expose errors before the long runs.

## Rules shared by every experiment

| Item | Choice |
|---|---|
| Split | 5,394 train / 600 validation / 5,794 test, with exactly 3 validation images per class |
| Input | 256×256, aspect ratio kept, zero padded |
| Batch size | 8 for scratch models, 16 for pretrained models |
| Data loading | Each set read once into `uint8` arrays, then batched with Lab 8's `BatchLoader` |
| Masks | Binarized at ≥128 before resizing, nearest-neighbour interpolation |
| Augmentation | Train only, factor 3: flip, ±15° rotation, scale/crop, brightness, mild colour, small occlusions |
| Loss | (BCE + Dice) + cross-entropy with label smoothing |
| Training | Mixed precision, default memory layout, warmup + cosine schedule, fixed number of epochs |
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
| C. Core, from scratch (Bonus 3) | Learning rate check on Base, then Base, Attention and BiFPN | 3 short + 3 long | How do the two required models compare, and does BiFPN help the original U-Net? |
| D. Backbones (Bonus 1) | 4 pretrained encoders with the Base decoder | 4 full | Which encoder is best? |
| E. Decoders (Bonus 3) | Attention and BiFPN on the best encoder | 2 full | How do Base, Attention and BiFPN compare? |
| F. Loss (Bonus 2) | Kendall uncertainty weighting | 1 full | Does automatic balancing beat fixed weights? |

- **Learning rate check in C:** 3 learning rates on the scratch Base model. Stage B tunes a pretrained encoder, so its best rate may not suit training from scratch.
- **Scratch BiFPN in C:** Bonus 3 asks for EfficientDet on the decoder side of the original U-Net, so it is also tested on the scratch encoder.
- **Reused runs:** the Base decoder result for stage E comes from stage D. Stage F is compared with the matching fixed-weight run from D or E.
- **Starting lengths:** short is 5 epochs, full is 15, from scratch is 40. Each epoch covers 3 augmented views of every training image.
- **Total cost:** about 4.8 million training images, or roughly 18 hours of pure training at the laptop's measured speeds, and about 23 hours with validation, loading and checkpoints. The T4 estimate comes from the speed test. Compare it with the weekly quota before stage A.
- **Time per stage (laptop reference, pure training):** A and B about 1.4 h together, C about 13.5 h, D about 1.8 h, E about 0.8 h, F about 0.4 h. This assumes EfficientNet-B0 for A, B, E and F. Attention and BiFPN on a pretrained encoder were not timed. Scratch Base and BiFPN are assumed to run at the scratch Attention U-Net's speed.
- **Schedule:** run A and B first, then split C over several Kaggle sessions, ideally one long model per session. Save a resumable checkpoint every epoch.
- **If time runs short:** skip the optional 3-seed repeats, then stage F. Cutting augmentation views from 3 to 2 saves about a third, but decide it before stage A because it must apply to every run.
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

- [ ] **1. Data:** repo files, Kaggle Dataset, notebook sections 2–4. *Done when the notebook reads the data on Kaggle, splits are exact, masks contain only 0 and 1, and overlays line up.*
- [ ] **2. Models:** encoders, decoders, losses, metrics. *Done when every combination outputs the correct shapes.*
- [ ] **3. Training code:** training loop, experiment configs, demo. *Done when the smoke test passes on the T4, a run resumes in a new Kaggle session, peak memory stays under 14 GB, and the speed test gives a time estimate.*
- [ ] **4. Training:** stages A–F on the Kaggle T4. *Done when all checkpoints and result files are saved.*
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
