# CropCare | Final review source material

## Problem and scope

CropCare screens tomato leaf photos from one plant or crop. A user needs to know whether to retake a photo or ask an expert to inspect a leaf. Lighting, background and image quality vary in the field. The project supports four reference labels: healthy, early blight, late blight and Septoria leaf spot.

## Implementation and user workflow

Upload, drag in or capture photos, or browse 25 archived field references. Preview and remove photos, analyze one or run a batch, then inspect the prediction, model score and next step. The app counts exact duplicates once, skips bad files, flags groups with possible disease and exports batch results as CSV. Two photos can be compared visually in the workbench. MobileNet and DINOv2 can also score the same selected photo.

The browser sends the image to a local Python server. Capture checks inspect resolution, brightness and detail. A cached MobileNetV3-Small model produces class scores. The system applies temperature scaling, calculates a conformal set of plausible classes, and compares labels across original, mirrored and rotated views. Uncertain scores or unstable labels can trigger an Unsure result. A group with only healthy predictions still needs human interpretation. Automatic treatment guidance is disabled. The app runs locally without a prediction API key.

## Training and data review

The team used transfer learning and 475 training photos for the current four-class pilot. Separate partitions support validation, calibration, policy development and testing. The local field-collection and review tools record labels and capture groups, check duplicates and help reserve independent plants or sessions for evaluation. The 25 demo photos come from the historical benchmark. Additional field candidates await verification.

## Measured evidence

These are original-view top predictions before scanner checks. The historical field set was previously examined.

| Measure | MobileNetV3-Small | DINOv2 with our classifier |
|---|---:|---:|
| Controlled photos correct | 45/49 | 47/49 |
| Historical field photos correct | 19/38 | 19/38 |
| Healthy field leaves recognized | 0/8 | 3/8 |
| Diseased field leaves called healthy | 0/30 | 2/30 |

DINOv2 is a frozen, pretrained image encoder. The team fitted a four-class linear classifier on its features. MobileNet supplies the screening decision. The optional DINOv2 readout supplies a second top label. Its scores lack probability calibration. On Healthy · Field 2, MobileNet predicts late blight and DINOv2 predicts healthy. On Septoria · Field 3, MobileNet predicts Septoria and DINOv2 predicts healthy.

## Contributions and next step

Reported contributions include integrating the local model with the web application, reviewing predictions and evaluation results, organizing training photos and GitHub, preparing duplicate and split-overlap checks and contributing to documentation. Confirm team members' names and individual responsibilities before presenting. Next milestone: verify fresh field labels and evaluate on held-out plants or capture sessions.

## App walkthrough

The 90-second narrated walkthrough uses six captures from the running app to show upload, leaf inspection, model comparison, batch review and field results. [Download the video (MP4)](https://raw.githubusercontent.com/pradip17k/crop-disease-risk-triage/main/docs/presentation/cropcare-walkthrough.mp4)

## Actual interface screenshots

![Desktop scanner with a real field photo](workbench.png)

![Mobile scanner](mobile.png)

![Visual reference comparison in the workbench](reference-comparison.png)

![Two models scoring the same original leaf](model-comparison.png)

![Measured results on the evidence page](evaluation.png)

Leaf photos shown in the workbench are attributed PlantDoc references (CC BY 4.0). Screenshots show them resized within the interface. [Photo credits and original sources](../../web/samples/credits.json) · [Project and setup](../../README.md) · [Measured evaluation](../../models/evaluation.json) · [DINOv2 experiment](../../experiments/dinov2-small-ridge/protocol.md)
