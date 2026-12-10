# Frozen DINOv2-Small field comparison

Fixed before fitting on 10 December 2026. Compare original-view top labels on the same four classes. The target is at least two of the eight healthy historical field photos. This cohort has already been examined.

- Audit the source-v2 manifest and use only its train role to fit a class-balanced ridge classifier. Use ImageNet normalization and a square 336-pixel resize on the original image. Concatenate the unit-normalized class token and mean patch token of the frozen DINOv2 ViT-S/14. No crop, augmentation or class-specific threshold.
- Choose ridge regularization from 0.1, 1 and 10 using controlled validation macro-F1. Break ties in favour of the stronger regularization. Freeze the readout before reading test images.
- Report the full matrix, accuracy, per-class recall and diseased leaves called healthy on controlled test and historical field. Compare the field predictions with the archived MobileNet top labels. No selection or retuning based on either test set.
- Keep deployment separate. The candidate requires probability and conformal calibration and an independently collected field cohort. Pretraining overlap with public leaf images is unknown.

## Reproduce the local run

Use the project Python environment with torch, torchvision, Pillow and NumPy. Place a clone of [the official DINOv2 repository](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) at `data/torch-cache/dinov2-source` and check out the linked revision. Save the [official pretrained ViT-S/14 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) as `data/torch-cache/checkpoints/dinov2_vits14_pretrain.pth`. The script checks their SHA-256 before loading. All photo processing and fitting run locally.

Run `.venv/bin/python -m ml.evaluate_dinov2` from the project root with the original source and historical field files present. The run writes the linear weights in `readout.npz` and the measurements in `comparison.json`. It requires the pinned encoder to interpret that readout.

## Observed tradeoff

Healthy field recall rose from 0/8 to 3/8. Both models got 19/38 right overall. The candidate correctly recognized 7/9 early blight, 4/10 late blight and 5/11 Septoria photos. It called one late-blight leaf and one Septoria leaf healthy. Controlled test accuracy rose from 45/49 to 47/49. These are original-view predictions on previously examined cohorts. Independent field evaluation and calibration are pending.
