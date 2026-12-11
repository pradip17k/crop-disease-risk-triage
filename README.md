# Crop Disease Risk Triage

A local web app that screens photos from one tomato plant or crop. The bundled MobileNetV3-Small model scores four classes: healthy, early blight, late blight and Septoria leaf spot.

[Final-review project brief and interface screenshots](docs/presentation/README.md) · [Download the narrated app walkthrough (MP4)](https://raw.githubusercontent.com/pradip17k/crop-disease-risk-triage/main/docs/presentation/cropcare-walkthrough.mp4)

## Latest field comparison

The **Research & evidence** page compares the live MobileNetV3-Small scanner with an experimental DINOv2 classifier. On the same historical field photos, healthy recall rose from **0/8 to 3/8**. Both models scored **19/38** overall. DINOv2 called **2/30** diseased leaves healthy, compared with **0/30** for MobileNet. On the controlled test, the models scored **47/49** and **45/49**, respectively. These counts use the original top label before scanner checks. The candidate requires independent field evaluation and calibration before deployment. [Protocol](experiments/dinov2-small-ridge/protocol.md) · [Per-photo comparison](experiments/dinov2-small-ridge/comparison.json)

## Run locally

Start the app from the repository root using the Python 3.12 environment:

```sh
.venv/bin/python server.py
```

Open [the local scanner](http://127.0.0.1:4180). For a fresh checkout, create the environment with `python3.12 -m venv .venv` and install `ml/requirements.txt` with `.venv/bin/python -m pip install -r ml/requirements.txt`. The model is included. Once dependencies are installed the scanner runs offline, binds to loopback, and processes scanner uploads in memory. After a model score is computed, the scanner saves only a SHA-256 file fingerprint in the local field-collection database.

### Screen a group of photos

The **Leaf workbench** opens with a filterable library of 25 field references. Select a thumbnail and choose **Analyze selected photo** to run that specimen alone and inspect its scores beside the original photo. Use **Upload photos** to open your own images in the **Batch** pane. Select a thumbnail to scan just that leaf. **Compare reference** puts a labelled PlantDoc photo beside yours for visual inspection. Changing the comparison photo does not affect inference.

After a successful scan, choose **Compare with DINOv2** to run the optional local encoder and trained tomato classifier on the selected photo. The workbench displays both original-view top labels. MobileNet supplies the screening recommendation. DINOv2 has no calibrated confidence score. Try **Healthy · Field 2** for a reproducible disagreement.

For a fresh checkout, install the extra dependencies with `.venv/bin/python -m pip install -r ml/training-requirements.txt` and follow the [encoder checkout and weights instructions](experiments/dinov2-small-ridge/protocol.md#reproduce-the-local-run). The trained linear readout is included in Git. Once the pinned encoder and weights are on disk, both models run locally without an API key.

Expand **Try 25 field reference photos** to select archived PlantDoc photos or load all 25 in an empty batch. The set contains seven healthy, six early blight, six late blight and six Septoria examples. The eight controlled PlantVillage examples remain available separately. Five are marked training photos. Both groups have photo credits and source labels. Batches containing references are marked as demos in CSV exports. The same field photos are browsable from Field collection and stay outside the fresh-capture totals.

1. Choose **Same plant** or **Same tomato crop**. Select or drop one or more JPEG, PNG or WebP stills. **Take a photo** requests the camera on browsers that support capture. Frame one leaf per photo in even light and tap the leaf to focus.
2. Check the previews, remove unwanted entries, then press **Analyze**. A byte-for-byte copy is counted once even if renamed. A damaged or unsupported file gets its own failure reason. Progress advances as the browser sends each pending photo to the same loaded local model.
3. Read the prediction, model score and next step for each usable image. A dim, overexposed, blurry or low-resolution image gets a retake reason before classification. A model score below the provisional threshold gives **Unsure** and requests expert review. A quality rejection has no class or score.
4. Read the group summary for class counts, retakes, expert reviews, failures and skipped duplicates. A disease among the top or plausible model labels flags the group for review, including when the displayed result is unsure. A group with only healthy predictions still has unconfirmed health. **Download CSV** saves per-photo results, scores on a 0–1 scale, actions, reasons, duplicate counts and the group flag. **Clear batch** starts a separate group.

If the server connection drops, leave the scanner tab open. Once the server is available, press **Resume** to retry the interrupted photo and finish the queue. Completed results stay in the tab. If the model was unavailable when you first opened the page, use **Reconnect**. Reloading or closing the tab clears its photos and results.

The default limit is 25 photos, each up to 5 MiB and 20 megapixels. The minimum side length for inference is 128 pixels. To change the batch capacity or score threshold, set these variables when starting the server. The threshold is a provisional screening setting, with no independently validated operating point.

```sh
TRIAGE_MAX_BATCH_FILES=12 TRIAGE_MIN_SCORE=0.80 .venv/bin/python server.py
```

Healthy field leaves are frequently misclassified. In the saved field benchmark, the model missed all 8 healthy leaves. Other crops and diseases outside the four classes are unsupported and can still receive a high score.

## Prepare verified data for retraining

Open the offline desktop reviewer. It uses Python with Tk, Pillow, the versioned 726-candidate manifest and the original photos under `data/`. The full candidate photos need to be restored separately on a fresh clone.

```sh
.venv/bin/python -m ml.review_candidates
```

Start with the healthy-labelled photos. Inspect the image and its publisher reference, then confirm the label with evidence, reject the image with a reason, or leave the decision pending. Record documented plant or session IDs within their source. If photos from different sources share a plant or session, give them the same **Shared ID for linked sources**. Save to resume later. The local review history is stored in `outputs/candidate-review.sqlite3`. The reviewer accepts a different manifest as its first argument and supports `--database` and `--root`.

The reviewer opens on pending healthy-labelled photos with natural backgrounds first. To see verified, rejected and pending counts for the whole queue and that priority subset, run `.venv/bin/python -m ml.review_candidates --status`. This reads saved decisions without creating a review log. Export rechecks image bytes and grouping links against the latest committed decisions. If another reviewer saves while the photos are being checked, run export again.

Once label, grouping and prior-overlap checks are approved, export the eligible rows and run the existing six-role splitter:

```sh
.venv/bin/python -m ml.review_candidates --export outputs/verified.csv
.venv/bin/python -m ml.make_field_splits outputs/verified.csv outputs/frozen.csv --root data
```

Review links propagate through pending and rejected photos as well. Only verified photos can enter the export. Linked groups stay together across training, validation, temperature calibration, conformal calibration, policy development and final testing. The final test accepts field-domain groups only. The splitter checks class coverage and the configured quotas before writing a split. The current candidate pool is still under review.

## Evaluate controlled and field predictions

```sh
.venv/bin/python -m ml.evaluate_domains
.venv/bin/python -m ml.evaluate_domains path/to/held-out-predictions.csv
```

The default command reads the saved source-v2 predictions. It prints separate JSON results for controlled and field photos, including support, correct count, recall per class and a confusion matrix with actual labels in rows and predictions in columns. The historical inputs reproduce 45/49 controlled and 19/38 field predictions correct, with healthy recall of 8/8 and 0/8 respectively.

For a future run, supply a CSV of held-out, independently labelled photos with the columns `image_id,domain,true_label,pred_label`. Use the four class codes `early_blight`, `healthy`, `late_blight`, `septoria` and domains `controlled` or `field` (`historical_field` is also recognized). The saved benchmark uses the model’s top class. For an evaluation of thresholded predictions, include `unsure` explicitly as a predicted label. These cases remain in the recall denominator. A class with no examples has null recall. Batch downloads contain observations and need independent reference labels before evaluation.

Run `.venv/bin/python -m ml.check_mirror` with the restored source-v2 validation photos to compare single-view predictions with averaged original and horizontally mirrored logits. The script checks three lighting conditions on the same controlled photos. This exploratory comparison leaves the live model and calibration untouched.

### Provisional orientation check

Each scored result includes historical field counts for the original top label when a matching evaluation is available. For example, 9 of the 26 historical early-blight calls matched their reference label, and 6 of those 26 photos were labelled healthy. These counts describe the archived cohort. They are also included in CSV and JSON exports.

The scanner runs each usable photo, its horizontal reflection and a 90° rotation through one cached model. A change of top class triggers **Unsure** and expert review. Scores and conformal labels use the original view. A disease in any view flags the batch. Prediction details and CSV show all three labels. Agreement can still be wrong.

Run `.venv/bin/python -m ml.check_orientation` with the original validation and historical field photos to replay this check before camera quality screening. At the default 0.70 threshold, the historical field replay flagged 3 additional errors and 3 additional correct predictions. Eleven errors still cleared both checks. Controlled validation flagged 1 additional correct prediction. Independent validation of the added check is pending.

## Run tests

```sh
.venv/bin/python -m unittest discover -s tests -v
node --test tests/test_batch.mjs
```

The JavaScript tests use Node.js 22 or later. The browser app needs no Node.js service.

## Actual inference

Install optional dependencies in an isolated environment with `python3 -m venv .venv` and `.venv/bin/python -m pip install -r ml/requirements.txt`. Place a trained 224×224 ImageNet-normalized ONNX classifier at `models/classifier.onnx` (input name `images`, output logits), and a matching `models/profile.json` produced by calibration. Model SHA-256 and class order must match. Restart the server. Images are sent only to the local Python process and are not written to disk. No external prediction API is used.

## What works now

- Responsive scanner, project-flow explanation and honest research-status page.
- Batch previews, duplicate detection, group summaries, CSV export, eight real reference photographs and downloadable per-photo JSON observations.
- Local inference adapter with model/profile integrity checking, capture heuristics, calibrated probabilities, conformal sets, energy-cutoff support and three-action triage.
- Pure-Python LAC/APS, temperature fitting from saved logits, ECE/NLL/Brier, prediction-set coverage and risk–coverage metrics.
- Tests for numeric calculations, triage and cross-partition group leakage.

## What is still pending

Broader field-representative data, representative negative data, fitting a useful unknown-input cutoff, stronger independent field evaluation, guidance curation and enabling a validated policy. The first pilot has actual measured results below; it does not establish reliable guidance.

Run checks with `.venv/bin/python -m unittest discover -s tests -v`. Calibrate saved logits with `python3 -m ml.calibrate input.json --output experiments/run-name --method LAC`. See its input contract in `ml/calibrate.py`; no example scores are experimental evidence. Outputs never enable guidance automatically.

The first scope candidate is tomato healthy/early blight/late blight/Septoria, subject to actual source/field label compatibility and sample counts. See `docs/PROJECT_FLOW.md` for the research protocol.

## Dataset audit and related-work decisions

Before training, prepare a CSV with `id,path,label,domain,role,group,sha256,source_url,license` and run:

```sh
python3 -m ml.audit_manifest data/manifest.csv --root data --output experiments/dataset-audit.json
```

Image paths are relative to `--root`. Roles are `train`, `validation`, `temperature`, `conformal`, `policy`, `test`. Capture group IDs must have consistent meaning across datasets and roles. Audit checks exact duplicates and declared groups; it cannot guarantee physical leaf independence or detect every near duplicate.

Calibration reports include macro-F1/confusion matrices, per-domain measurements and per-class conformal coverage. See `docs/RELATED_WORK.md` for the related repositories/papers reviewed, the changes adopted, and limitations. These changes improve evaluation readiness; they are not new model-performance results.

## Reproducible baseline pipeline

`ml/prepare_manifest.py` freezes deterministic capture-group splits from a labelled, provenance-bearing inventory. `ml/train_baseline.py` implements a CPU MobileNetV3-Small frozen-feature classifier baseline, selects by validation macro-F1, verifies ONNX tensor parity and exports saved logits for calibration. The baseline training script has been executed successfully for pilot-v1, including ONNX parity checks. The tested dependency versions are in ml/environment-lock.txt.

```sh
python3 -m ml.prepare_manifest data/inventory.csv --root data --output data/manifest.csv
python3 -m ml.train_baseline --manifest data/manifest.csv --root data --output experiments/baseline-v1
python3 -m ml.calibrate experiments/baseline-v1/calibration-input.json --output experiments/baseline-v1-lac
```

Install `ml/training-requirements.txt` in an isolated environment first. Freeze tested dependency versions once the environment is verified. All six roles must cover the chosen classes before training. No accuracy claim follows from code existing.

## First real pilot (5 November 2026)

480 pinned original PlantVillage tomato photos, one per publisher-recorded leaf: 250 train, 39 validation, 47 temperature, 62 conformal, 27 reserved policy and 55 test. The demo image exact byte hashes were excluded. Source selection is a small hash-selected cohort, not the full dataset.

- Controlled test: 90.9% accuracy; macro-F1 0.906; LAC coverage 89.1%.
- PlantDoc field-style check: 42.1% accuracy on 38 known images; macro-F1 0.352; LAC coverage 42.1%.
- Unknown energy ranking: AUROC 0.512 on 19 same-crop unfamiliar disease images. This does not support reliable unknown detection.
- Guidance remains disabled. Live predictions request expert verification or recapture; high confidence is not enough.

The healthy reference photo is currently misclassified with high confidence. The UI explicitly displays model disagreement with a known reference label. Do not replace this result with a preset success.

Seventeen tests pass in the virtual environment, including real inference, quality gating and model/profile integrity. See docs/PILOT_RESULTS.md and the Research & evidence page.

## Active research pilot: source-v2

The active local bundle is now source-v2; the original pilot is preserved in models/archive/pilot-v1. Source-v2 uses475 training images, stronger training-only augmentation and partial feature fine-tuning after3 warmup epochs. Exact protocol and pre-training dataset amendment: docs/SOURCE_V2_PROTOCOL.md.

New controlled test:91.8% accuracy on49 images. On the reused38-image historical field benchmark:50.0% accuracy, but healthy recall remains0/8. This is not independent proof of improvement or farm reliability. Healthy conformal calibration has only1 image. Automatic guidance remains disabled.25 tests pass. The Project flow page distinguishes actual active components from unvalidated/pending work.

## Data checkpoint — 6 November 2026

44 tests pass locally, including real ONNX inference. Data review has produced726 candidate representatives from834 original downloaded candidates, including222 natural-background candidates and only31 healthy-labelled natural-background candidates. Physical capture independence and source labels still need review; no new splits or retraining have been run. A separate40-image healthy expansion remains quarantined. See PROJECT_STATUS.md for the latest resume point and docs/HANDOFF.md for history.

## Repository contents

Code, tests, active/archived model bundles, saved training checkpoints, calibration/evaluation records, dataset manifests and review metadata are versioned. The active model’s475 training photographs are included in training_images/ with attribution and a manifest. Other downloaded dataset photographs, user check images, generated contact sheets, runtime caches and the Python environment remain local. The eight attributed UI sample photos are included; see web/samples/credits.json. Download provenance and licences are recorded in manifests and docs/FIELD_DATA_PROTOCOL.md. Re-running photo audits requires restoring the referenced source images; a Git checkout alone is not the full training dataset.

For a fresh checkout, use Python3.12: `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r ml/requirements.txt`. The included active model enables local inference. Training requires the additional ml/training-requirements.txt dependencies and restored datasets. Version details from the tested environment are in ml/environment-lock.txt.

## Browse the training photographs

Open [training_images/](training_images/README.md) for the475 photographs actually used to train source-v2, organized into healthy, early_blight, late_blight and septoria folders. These download with a normal clone.

## Compare backgrounds on one leaf

Open **Compare backgrounds** from the scanner or evidence page. Capture two fresh photos of the same independently verified healthy tomato leaf. Use its natural background first, then slide a plain card behind it while keeping angle, light and distance similar. Supply unique plant, session and leaf IDs and a verification note. The comparison shows the change in healthy score in percentage points and both screening outcomes. One pair cannot establish causation.

Save the original photos separately. The local study log in `outputs/background-study.sqlite3` stores metadata, scores and hashes. Preserve it with the review log when moving computers. The reviewer excludes study-linked capture groups from verified exports, and the field splitter checks file hashes and matching plant/session tags. Use globally unique tags for study captures. These checks cannot identify an untagged related photo or an undocumented test set. Collect independent photos separately for evaluation.

Run `.venv/bin/python -m ml.review_candidates --status` for the healthy collection shortfall. The estimate assumes all eligible pending labels pass and enough independent groups exist. Run `.venv/bin/python -m ml.check_orientation` to reproduce the historical replay shown on the evidence page. The domain evaluator counts both directions of healthy/diseased misclassification and reports unsure cases separately.

### Three-view classifier experiment

The live scanner uses view disagreement as an uncertainty signal. An offline candidate instead averages the three views' logits before choosing a class. Reproduce the paired comparison with `.venv/bin/python -m ml.evaluate_three_views`. It uses the original source temperature and conformal partitions to recalibrate the candidate. The saved [comparison](experiments/source-v2-three-view/comparison.json) includes changed predictions, per-class counts and confusion matrices for both classifiers. Both achieved 45/49 on the exposed controlled test and 19/38 on the historical field cohort. Both missed all eight healthy field leaves. The candidate remains experimental.

### Collect tomato field photos

Open [Field collection](http://127.0.0.1:4180/#collection). Enter the visit date and session ID once. Give each physical plant a stable ID and save one or more original natural-background photos. Selecting the same file twice counts it once. The collection totals show distinct plants and sessions alongside photo count.

Record a reference label, reviewer and supporting observation before revealing any prediction. Choose **Uncertain** if the evidence is insufficient. Keep predictions hidden for potential evaluation plants. A scored photo from the regular scanner or the collection reveal marks its linked plant/session group as exposed for future verified exports and split checks on this installation. This also works if you scan first and collect later. A capture-quality rejection with no model score leaves the group eligible for further review. Scoring records no filename, image bytes or score in the fingerprint table. The new scanner history starts with this version. Exact matches detect renamed files; edited copies still need overlap review. Recheck frozen splits before use, since scanning can happen after export.

Photos and observations stay in the local collection database under `outputs/`. To pass a recorded batch to the existing reviewer, create a new snapshot and matching review log:

```sh
.venv/bin/python -m ml.field_collection --snapshot outputs/captures-v1.csv
.venv/bin/python -m ml.review_candidates outputs/captures-v1.csv --database outputs/captures-v1.sqlite3
```

The snapshot includes pending rows so plant/session links survive review. Confirm physical grouping and check prior-image overlap before exporting verified rows. Keep the collection and background-study databases with the review workspace when checking eligibility. First labels remain in the collection database.

The [Research & evidence](http://127.0.0.1:4180/#evidence) page includes the six archived PlantDoc photos labelled healthy whose highest original model score was early blight. Each card shows the original score, a replayed scanner action and the source photo. Rebuild the local gallery with `.venv/bin/python -m ml.build_error_gallery` when the archived photos and matching model are installed.

Field coverage by label shows how many photos have each first-review label and how many separate plant/visit groups still have predictions hidden. A group containing several labels can contribute to several rows. The reveal button shows how many linked photos its action affects. Pending and uncertain reviews have separate counts.

### Experimental class-average model

The offline centroid candidate uses the frozen source-v2 feature extractor and four class averages fitted on its original 475 training photos. Use the training dependencies and the original, checksum-matched source and historical field images to reproduce it:

```sh
.venv/bin/python -m ml.evaluate_centroids --output outputs/centroid-run
```

This writes a standalone ONNX classifier and a paired comparison to a new directory. Use the scanner's original 224×224 RGB preprocessing and take the highest `class_scores` entry in the report's `class_order`. The scores are uncalibrated. [Measured results](experiments/source-v2-centroids/comparison.json) include per-class confusion matrices and changed predictions. Source-v2 remains active because the candidate lost controlled validation accuracy (32/38 versus 38/38) and controlled test accuracy (42/49 versus 45/49). The reused historical field benchmark improved from 19/38 to 20/38, with healthy recall moving from 0/8 to 1/8. Independent field evaluation is pending.

On Apple Silicon the scanner uses up to four CPU threads per model call. Other machines default to up to two. Set `TRIAGE_INFERENCE_THREADS` to a positive integer before starting the server to override this setting. Photos still receive separate original, mirrored and rotated checks.
