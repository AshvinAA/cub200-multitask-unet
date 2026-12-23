# Development plan: cub200-multitask-unet

`PLAN.md` holds the design choices. This file is the order of work.

**Training machine: not decided.** It will be the RTX 3060 laptop (6 GB) or a Kaggle T4. The code must run on both, and the choice is made at the end of Phase 3.

## Phase 0: Setup
- Add `.gitignore`, `requirements.txt` and a CPU Python environment (with `uv`) on this PC for small tests.
- You confirm: faculty approval for pretrained encoders (needed before Phase 4), and a fresh repo or this one.
- Image size is settled at 256 px on either machine.
- **Done when** PyTorch imports here and the data, checkpoint and results folders are set in one config cell.

## Phase 1: Data
- Build `data.py` (loading, masks at ≥128, padding, augmentation) and save the 5,394 / 600 / 5,794 split.
- Write notebook sections 1–4: setup, class distribution, 3×3 overlay grid, preprocessing and augmentation previews.
- **Done when** there are 3 validation images per class, masks hold only 0 and 1, and overlays line up.

## Phase 2: Models
- Build the scratch U-Net encoder, 4 pretrained encoders, the classifier head, and Base, Attention and BiFPN decoders.
- **Done when** every encoder and decoder pair gives a 1-channel full-size mask and 200 class scores.

## Phase 3: Training code and demo
- Write losses, metrics, the training loop with resume, experiment configs, `predict(index)` and `predict_file(path)`.
- Check that the optimizer holds every parameter; Lab 8's joint training leaves out the bottleneck and classifier.
- Run `SMOKE_TEST` and a short speed test on the laptop, on Kaggle, or on both, then **choose the training machine**.
- **Done when** a model overfits 20 images here, and on the chosen machine `SMOKE_TEST` passes, an interrupted run resumes, and peak memory stays under 5 GB.

## Phase 4: Experiments (about 23 hours on the laptop, not yet timed on Kaggle)
- Run every experiment on the chosen machine. Do not switch partway through a comparison.
- **A and B:** 3 preprocessing runs, then 8 optimizer and learning rate runs, all on EfficientNet-B0.
- **C:** short learning rate check for scratch models, then scratch Base, Attention and BiFPN (Bonus 3).
- **D, E and F:** 4 pretrained encoders, then Attention and BiFPN on the best one, then Kendall loss weighting.
- **Done when** every run has a checkpoint and a metrics file, with all choices made on validation data only.

## Phase 5: Results and viva
- Run the test set once; add the results table, loss curves, confusion heatmap, failure cases and conclusions.
- Write the README and viva notes, then rehearse the demo on images from outside the dataset.
- **Done when** the notebook runs top to bottom from saved checkpoints and you can explain every block.

If time runs short, skip the optional 3-seed repeats first, then F. Using 2 augmented views instead of 3 saves about a third, but decide that before stage A because it must apply to every run. Never cut Base, Attention or the required metrics.
