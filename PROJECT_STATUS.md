# Project status — read this first

Last updated: 7 November 2026, Nepal time.

This is the current project reference. Update it after each meaningful implementation, experiment or user decision. Historical details live in docs/HANDOFF.md; actual metrics come from saved experiment files, not recollection.

## Fixed user requirements

- College mini project built around the supplied proposal: crop leaf classification + calibrated confidence + conformal prediction + unknown-input checking + three-action triage (guidance / recapture-monitor / expert).
- Good working demonstration, clear presentation, restrained attractive appearance. No flashy or misleading interface.
- `main project` is the actual project. Sibling LeafLens and external GitHub projects are references only. Do not edit, merge or push to LeafLens.
- Show at least three clickable real reference photographs. Preset results must not masquerade as photo inference; scanner demo buttons have been removed.
- Investigate paddy as second crop; corn is fallback. Neither has a trained model yet. Tomato-only was an initial engineering choice, not the final scope promised by the proposal.
- Latest user steering: prioritize licensed field data, field-inclusive retraining with a frozen DINOv2 comparison, mixed-domain calibration, domain routing and triage ablations. Keep guidance disabled; paddy/corn are future work. Usage tracking remains suspended. Completed one-time continuation was removed on 5 November.

## Built and verified

| Component | Current state |
|---|---|
| Scanner / sample selection / local upload | Working |
| Project flow / measured evidence page | Working |
| Local server | `.venv/bin/python server.py`, http://127.0.0.1:4180 |
| Actual inference | source-v2 MobileNetV3-Small tomato research pilot; original v1 archived; cached ONNX/profile integrity checks |
| Dataset preparation | Original PlantVillage photo download, declared leaf grouping, deterministic split manifest and checksum/leakage audit |
| Training | CPU frozen-feature baseline executed; validation macro-F1 selection; ONNX parity verified |
| Calibration/conformal | Separate probability/conformal splits; LAC live, APS comparison; nominal90% coverage under assumptions |
| Unknown-input scoring | Energy score implemented; measured ranking poor; no validated live cutoff |
| Quality checks | Exposure/detail plus alpha/checkerboard-cutout heuristics; not a learned leaf detector |
| Guidance | Disabled: no validated policy or complete curated management KB |
| Tests | 50 passing in `.venv`, including actual ONNX inference |

## Actual pilot-v1 evidence — do not overwrite

480 original source photos, one per publisher-recorded leaf; four tomato classes. Split counts:250 train /39 validation /47 temperature /62 conformal /27 policy /55 test.

- Controlled test:90.9% accuracy, macro-F1 .906, LAC coverage89.1%.
- Field-style test:42.1% accuracy on38 known images, macro-F1 .352, LAC coverage42.1%.
- Unknown energy AUROC .512 on19 same-crop unfamiliar disease images: no reliable rejection evidence.
- Full traces: data/manifest.csv; data/source-summary.json; experiments/pilot-v1*; models/evaluation.json; docs/PILOT_RESULTS.md.
- Test/field cohorts have now been inspected. They cannot be reused as blind final tests after tuning.

## Known pilot-v1 failures — do not hide or hardcode away

1. Healthy reference photograph predicted Septoria with high confidence.
2. User-reported healthy watermarked multi-leaf photograph (`images.jpeg`) predicted early blight .9758; healthy status is user-reported, not independently verified.
3. Different original PlantVillage early-blight check predicted late blight .8916, even though recorded leaf group was absent from pilot.
4. Checkerboard stock cutout predicted Septoria .7385. A generic input guard now requests recapture without inference. This fixes the input-type handling, not classifier accuracy.

Local error records: data/error-analysis/. Never train on these and then call the same examples independent tests. No image-specific label override, no confidence thresholds fitted on final tests, no diagnosis guarantee from singleton sets. Model UI leads with triage action and marks the candidate unverified; scores remain inspectable.

## Latest improvement: per-class error review

`ml/report_errors.py` now generates `models/error-review.json` from frozen saved logits, without retraining or threshold fitting. It includes per-class recalls/confusions, descriptive score>=0.8 errors and Wilson 95% intervals (independence assumption explicitly stated).

Measured field failures: healthy0/8 correct, late blight4/10, Septoria3/11, early blight9/9. Overall22/38 field errors, including17 errors with model score>=0.8. This is a systematic field-generalization problem, not just a confusing UI. Controlled test has5/55 errors, none with score>=0.8. These are small cohorts; do not treat class performance as a precise population estimate.

23 tests pass. No model weights, calibration thresholds or claimed accuracy changed in this milestone.

## Immediate priorities

1. Review source-v2 per-class errors and predeclare the next experiment before fitting it.
2. Prioritize audited, field-representative training and development data, especially healthy leaves; preserve both completed pilots and keep user check photographs out of training/calibration.
3. Build independent field-development/calibration data and separate unseen-disease/non-leaf groups; do not silently treat previously inspected field tests as new development evidence.
4. Measure accepted error at useful coverage, per-class/domain calibration and set coverage with uncertainty estimates.
5. Continue actual paddy file/label/license/group audit; do not add a decorative crop option that uses the tomato model.
6. Curate guidance and evaluate policy before enabling automatic management advice.
7. Re-run tests, verify app behavior and update this file plus HANDOFF after every milestone.

## Next-session entry point

Usage tracking is suspended at the user’s request; do not query or report it unless asked again. Current preview process last started as session8444. Inspect port before launching another server. Environment:project `.venv` Python3.12; locked versions in ml/environment-lock.txt. System Python3.14 lacks ML dependencies. curl uses working system TLS; do not disable certificate verification.

No main-project GitHub repository has been created. Earlier LeafLens draft PR#1 is unrelated to this main implementation and must remain untouched.

## Activity log

- 5 Nov 2026: Created this canonical status record and project AGENTS.md instructions for persistent reference/update discipline. Added a reproducible per-class failure review and two tests. Preserved original model and all known failures.

## Executed source-v2 and refreshed flow

User asks to ignore usage tracking for now; no limit checks/reports. Updated app flow with eight labelled stages, actual readiness, two active triage outcomes and crop roadmap; browser checked.

Predeclared source-v2 experiment tests stronger augmentation and final-three-feature-block fine-tuning after3 classifier-only warmup epochs. Dataset audit yielded391 additional valid groups, not the requested880; protocol amended before fitting to reuse original250 TRAIN-ONLY groups, giving641 images and475 training examples. All original non-training groups and the public check-photo group remain excluded; two tests verify these boundaries. Training completed in experiments/source-v2; ONNX parity and25 tests passed. source-v2 is now the active research pilot after explicit disclosure; original files archived under models/archive/pilot-v1. Guidance remains disabled.

## Source-v2 measured checkpoint

- Matched development validation38 images: original pilot macro-F1 .9544; selected source-v2 macro-F1 1.0. Selection score is not independent test evidence.
- Fresh grouped controlled test49 images:91.8% accuracy, macro-F1 .912; LAC coverage95.9%, mean set size1.143. APS coverage93.9%, mean size1.796. Different controlled test cohort from pilot-v1, so do not directly rank the two controlled accuracies.
- Same previously inspected38-image field benchmark:50.0% accuracy, macro-F1 .432, LAC coverage55.3%. Healthy field recall still0/8; no reliable field diagnosis. This is a historical comparison, not a new blind result.
- Only one healthy conformal-calibration image. Per-class calibration evidence is inadequate; do not enable guidance.
- Original training groups reused only in training; every original non-training group and public-check group excluded. New untouched source roles are separate.
- Runtime and API both verified as source-v2; source-v1 archive preserved. Error-review generation now verifies profile/logit model hashes to prevent reporting old logits under the new temperature.
-25 tests pass, including experiment-boundary checks. UI flow shows eight stages with actual statuses, active recapture/expert paths, disabled guidance and paddy/corn roadmap.

## Deferral analysis checkpoint — 5 November

Reviewed the user-supplied `deferral_analysis (1).py`. Adapted its useful reporting into `ml/deferral_analysis.py`, reusing probabilities, conformal inversion, actual decision policy and Wilson intervals. Corrected invented monitor actions, empty-set priority and confidence tie-breaking masquerading as pure set size. Existing confidence metrics remain available; new analysis adds raw-softmax/calibrated-confidence/pure-set-size ablation with whole tied-score blocks and explicitly defined step AURC.

Executed on saved source-v2 predictions only; outputs in `experiments/source-v2-deferral/` (report.md, report.json, predictions.csv, risk_coverage.csv). Replayed actions assume capture quality passes and unfamiliar=False; these are not logged end-to-end app outcomes. Controlled singleton accuracy40/42 (95.2%); historical field15/26 (57.7%). All87 known predictions deferred, so accepted coverage0 and accepted accuracy undefined. Historical unknown energy AUROC0.5956 on19 unknown versus38 known, copied from matching prior evaluation. No new fitting or independent test claim. 30 tests pass. No plotting dependency installed; curve coordinates exported as CSV.

Next data work must reserve additional training/validation and temperature-fitting groups alongside the requested conformal calibration, threshold-tuning and sealed final test sets. Already inspected PlantDoc images cannot become an untouched final test. Aim for100+ images in each requested field evaluation role with healthy leaves represented, subject to actual licensed independent groups; targets are not achieved counts. DINOv2 superiority remains an unverified hypothesis. Background removal and domain routing require development ablations; neither is implemented. Current field accuracy50%, healthy0/8 remain report limitations. Guidance remains disabled; paddy/corn future work only.

## Field-data acquisition and audit — 5 November

Verified primary publisher licences (CC BY4.0) and pinned versions: PlantDoc training partition at5467f6012d78d1c446145d5f582da6096f852ae8; Mendeley jttrv2w27r v2; CCMT bwh3zbpkpv v1 raw healthy/Septoria only. References and full pre-fitting protocol: docs/FIELD_DATA_PROTOCOL.md; targets configs/field-data.json. Ambiguous CCMT leaf blight and augmented images excluded.

Executed ml/inventory_field.py --download-per-class100. Inventory4604 files (~406MB), including905 labelled healthy. Downloaded/audited834 deterministic candidates (255 labelled healthy);830 quarantine rows,2 exact overlaps with earlier images excluded,1 truncated image and1 publisher-checksum mismatch. Quarantine is not training-ready. File counts are not independent leaf counts. Metadata and download provenance retained in data/field-development/. No inference run on these images.

Executed ml/review_field_duplicates.py:2 exact pixel-duplicate groups (no conflicting labels),38 perceptual candidate pairs pending review. dHash<=4 is only a screening heuristic; rotated/cropped duplicates and physical leaf/capture identity remain unresolved. Existing historical/source exact-byte overlap checked; perceptual comparison against all prior cohorts remains unfinished. No final-test roles assigned. No model retraining or new accuracy result.

Flow page updated with data-audit progress and paddy/corn future-work wording.33 tests pass; JS syntax check passed. Next: resolve checksum anomaly, review duplicate/background/label/capture groups (including old-cohort perceptual overlap), expand healthy/source-balanced downloads as needed, then freeze six role partitions. Targets100+ field images each in conformal/policy/final test with25+ healthy per role remain targets, not achieved splits. Never manufacture independence or treat the38 historical field images as unseen final evidence.

## Reviewed field duplicates and prior overlaps — 5 November

Re-downloaded both flagged files. Bangladesh Healthy_62.jpg now matches the publisher SHA and decodes; preserved initial mismatched payload under rechecks/. CCMT healthy443_.jpg still matches publisher SHA but is truncated; exclude it. Rebuilt cached download audit:831 quarantine,2 initial exact prior overlaps,1 bad file.

Visually reviewed38 near-pair candidates in5 contact sheets.21 pairs show the same scene/derivatives (including a cross-label scene);17 show different photographs but do not establish independent leaves. Review decisions with input hashes saved to visual-pair-review.json. Several inspected Bangladesh/CCMT images are detached leaves on plain backgrounds; field collection origin must not be equated with natural field-scene domain. No diagnosis labels validated from visual inspection.

ml/field_prior_overlap.py screened834 candidates against934 unique earlier source/field/reference/user image paths, no decode failures.3 candidate pairs matched prior field images; all3 visually confirmed. Includes1 additional recompressed/resized scene beyond2 earlier byte overlaps. Saved prior-overlap.json and prior-visual-review.json. Whole-image dHash can miss crops/rotations; no claim of complete independence.

ml/stage_field_review.py propagates prior exclusion and label conflicts through reviewed duplicate components; picks one deterministic representative per otherwise eligible scene. staged-review.csv has805 pending capture/background review,21 duplicate copies,4 conflicting-label images,3 prior-scene overlaps,1 bad file. All roles unassigned; physical capture groups unresolved; training_ready=false.37 tests pass including propagation, deterministic representative, conflict and unknown-ID checks. Next: background annotation and capture-sequence review of805 remaining candidates, augment download pool if natural-field quotas fail, freeze independent split roles only after readiness checks. Current model/accuracy unchanged.

## Scanner score visibility fix

User reported Analyze showing no percentage. Live status and POST /api/analyze verified working. UI previously hid headline score for unvalidated model and collapsed score details. Added visible labelled model score and expanded class-score details; retained expert/recapture lead and diagnostic caveat. Added30-second request timeout. JS syntax passed. Actual healthy reference test returned Septoria .857154 with expert referral: known classification failure remains, no accuracy fix claimed. Reload browser for frontend changes.

## End of day — 5 November 2026

User requested a saved summary and stopping for the day. Comprehensive resume checkpoint: docs/DAY_SUMMARY_2026-11-05.md. Main priority is actual field/healthy classification reliability; expert verification is only a recommendation, not an expert service or proof of error detection. Current model remains unchanged. Resume only when asked.

## Deadline steering

User reports10 days left and explicitly asks to focus on the project, considering presentation later. No deck created. See docs/TEN_DAY_PLAN.md for bounded tomato-only work, data/training/evaluation milestones and stabilization buffer. Immediate next task remains scene-domain/capture review of805 candidates, followed by independent splits and field-inclusive training. No new crop scope or UI decoration. This is a plan, not a scheduled automation or promise of accuracy.

## Latest usage preference — supersedes suspension

User again requests managing usage limits. Use focused milestone batches, cached data, targeted tests and bounded experiments. Prioritize data review and one field-inclusive model before optional comparisons. Save restart instructions and completed/pending work after meaningful milestones. Remaining allowance requires an actual reading; no fabricated percentage, assumed reset time or guarantee of a pre-limit warning. No reset automation created.

## Background screening — 6 November 2026

Visually screened all805 remaining candidates using nine hashed contact sheets. Preliminary domains:237 natural-background,520 staged/plain,35 ambiguous,13 composite/illustration. Only44 healthy-labelled natural-background candidates; insufficient for75 healthy across conformal/policy/test alone. These counts are not independent validated leaves.

Saved decisions, screened-review.csv, summary,53 possible capture links and10 priority healthy-label checks under data/field-development/background-review/. Enlarged review of3 cross-label candidates confirmed1 same-scene label conflict (2 quarantined images);2 are different photographs with identity unresolved.50 candidate pairs remain pending.13 composites quarantined. Original staged-review.csv preserved; use screened-review.csv for new exclusions. Physical groups remain unresolved, roles unassigned, training_ready=false.

Added reproducible sheet/report tool with identity/hash validation and3 tests; full suite40 passed including actual ONNX inference. No retraining or new accuracy result. Next: enlarged pair/ambiguous-domain and label review, propagate groups/exclusions, expand natural-background healthy data before independent role freeze. Details: docs/BACKGROUND_REVIEW_2026-11-06.md.

## Capture consolidation and healthy expansion — 6 November 2026

Reviewed all53 capture candidates:32 same-leaf/scene links,9 precautionary keep-together links,1 confirmed cross-label scene,11 different photographs with physical identity unresolved. Enlarged all35 ambiguous thumbnails:26 assigned broad background categories,9 remain uncertain. Flagged17 screened images for source/species/label review; no automatic relabelling.

Consolidated all834 original downloads with original duplicate groups and propagated exclusions.726 candidate representatives remain (504 staged/plain,222 natural-background); natural-background labels:31 healthy,59 early blight,64 late blight,68 Septoria. Exclusions/statuses:58 duplicate/related captures,6 label-conflict images,18 source-label concerns,13 composites,3 prior overlaps,1 bad file,9 background-provenance cases. Reviewed component IDs do not establish independent plants; physical groups unresolved, roles unassigned, training_ready=false.

Downloaded40 additional CCMT healthy candidates (~2MB), preserving the original batch and predeclaring filename-neighborhood convenience sampling. All decode and match publisher checksums;1 exact match with the original batch,39 quarantined. Thumbnail screen:20 natural-background candidates,3 plain,17 ambiguous closeups. Full old-cohort overlap and capture/label review pending; not added to the726 count.

Added ml/consolidate_field_review.py with transitive prior/conflict propagation, precautionary grouping and hash checks.44 tests pass including actual ONNX inference. No model retraining or accuracy change. Current resume artifacts: data/field-development/background-review/consolidated-review.csv, consolidated-summary.json, capture-review.json and healthy-expansion/. Next: complete expansion overlap/group audit and source-label provenance; resolve realistic data/split scope before fitting.

GitHub: user explicitly requests a new PUBLIC pradip17k/crop-disease-risk-triage repository and terminal-based creation/push. Preparation in progress; LeafLens remains untouched.

## GitHub publication — 6 November 2026

Created public repository https://github.com/pradip17k/crop-disease-risk-triage using GitHub CLI at the user’s request. Initial project commit6534883 pushed to main; origin configured and tracking origin/main. Code, models/checkpoints, experiment results, manifests and review metadata included. Downloaded datasets, local user-check images, contact sheets, environment and caches excluded by .gitignore.44 tests passed before publication. LeafLens untouched.

## Shareable training-image folder — 6 November 2026

Added training_images/ with475 original active source-v2 train-role photographs grouped by class, manifest with source URLs/groups/hashes, and PlantVillage CC BY-SA3.0 attribution. All475 copies verified against saved SHA-256 values; evaluation/calibration roles and untrained field candidates excluded. Original data paths and model unchanged.

## Reviewed supplied split tools — 7 November 2026

Adapted supplied grouping/split script and healthy-review checklist to existing provenance and six-role protocol. Added ml/field_review_manifest.py, ml/make_field_splits.py, docs/HEALTHY_LABEL_REVIEW_CHECKLIST.md and docs/SUPPLIED_SPLIT_REVIEW.md. Grouping unions shared session/plant/site/physical/scene/hash/path/cross-source identities and requires documented review; field-only final test and all-class/configured quota checks fail closed. No synthetic plant/session identities or disease relabels.

Built data/field-development/review-v1/candidates.csv:726 pending representatives,214 healthy-labelled (31 natural-background,183 staged/plain), dataset version review-0bba5f3c907bfb68.726 original file checksums verified;117 top-level EXIF records,67 candidate dates, no independence inferred.40-image expansion remains separate. Attempted real split refused missing evidence; no splits.csv created, no training run.50 tests pass. Next: provenance-backed session/plant and healthy-label review in this ledger, complete expansion overlap audit, then approve a documented subset or revise infeasible quotas before freezing roles. Data/domain limitations are measured; leakage in the historical50% score and architecture irrelevance remain unproven hypotheses.

## App running and healthy-expansion overlap audit — 7 November 2026

Started local server at http://127.0.0.1:4180 (session60082; check port before future starts). GET /api/status confirms source-v2 connected. Actual POST /api/analyze on early-blight UI reference returned early_blight score0.76837 with recapture recommendation; this is an individual smoke check, not new accuracy evidence.

Executed ml/audit_healthy_expansion.py on all40 added healthy images against1767 existing source/field/reference/user-check/original-batch image paths; no decode failures. Checked exact pixels plus dHash of rotations and an80% center crop. Found1 exact prior match (healthy5_.jpg) and2 within-batch candidate pairs; enlarged visual review confirms both same-leaf pairs (healthy6/7 and healthy8/9). Hashed audit and visual decisions saved in healthy-expansion/. No additional independent healthy count claimed; other related captures and labels remain unresolved. No model update or new split.


## Sample based mini project report — 12 November 2026

Prepared a local 28-page DOCX in the workspace Project Report folder using the supplied HKBK/VTU mini-project sample. Includes all eight chapters, architecture, local API specification, actual source-v2 metrics and field confusion matrix, references, and setup/reproducibility appendices. Team names/USNs, guide/coordinator details and signatures remain placeholders; institution/year copied provisionally from the sample await confirmation. All 28 rendered pages visually reviewed and contents numbering checked. Original sample unchanged. Report preparation test run:50 passed. No retraining, new split, changed inference policy or new accuracy claim. Current app needs no external prediction API key. Report stays local and has not been published to GitHub.

## Three-view classifier experiment — 6 December 2026

Compared one fixed equal-weight mean of original, reflected and rotated logits with the frozen source-v2 classifier. Refit candidate temperature and LAC on their original 32- and 25-photo partitions. Historical field top-label accuracy stayed 19/38 and healthy recall 0/8. The only changed field prediction moved from early blight to late blight on a healthy leaf. Controlled top-label accuracy stayed 45/49, with one corrected and one newly incorrect prediction. Saved paired counts and changed image IDs in experiments/source-v2-three-view/comparison.json. No field fitting, new training, deployment or independent field validation. The review ledger still has zero verified candidates. The next model fit needs labelled, grouped field development photos.

## Field collection and historical error gallery — 6 December 2026

The local app now saves original field captures by plant, visit date and session. It locks the first human label and supporting evidence before an optional prediction reveal. A checksum prevents duplicate files from inflating counts. Review snapshots retain pending grouping links. Verified export and split checks exclude groups whose predictions were revealed. The existing candidate ledger and model weights were not modified.

Research & evidence now displays all six historical PlantDoc healthy-to-early-blight errors with attributed photo previews, archived scores and a replayed next step for each. Ran the 77 Python and 6 JavaScript tests and a mobile-width browser check with temporary capture data. Original field accuracy is still 19/38 and healthy recall is 0/8. Next work requires real field observations with independently supported labels and sufficient distinct plants.

### Field coverage by label — 6 December 2026

Field collection now counts labelled photos and unrevealed plant/session groups for each class. It displays pending and uncertain reviews and how many linked photos a reveal affects. The counts use the split pipeline's grouping and exposure logic, including background-study exposure. The live collection is empty. Checked the collection view at mobile width and ran all 78 Python and six JavaScript tests. Field performance still needs independent data and evaluation.

### 25 field reference photos — 6 December 2026

Added 25 distinct, attributed original PlantDoc photos from the historical benchmark to the scanner and collection browser. Dataset labels are seven healthy and six each for early blight, late blight and Septoria. The default batch holds all 25 and still honors a configured limit. A mobile-width Chrome test submitted the complete demo batch to the local model and got 22 expert reviews, three retakes and zero failures. All 78 Python and seven JavaScript tests passed. The photos add demonstration coverage. The candidate reviewer separately lists 31 healthy-labelled natural-background photos pending verification; all 31 files exist locally.

### Healthy field candidate prescreen — 6 December 2026

Inspected all 31 healthy-labelled natural-background candidates without classifier inference. Saved a per-photo visual observation in the local candidate review log and a readable copy in outputs/healthy-field-visual-review.csv. Eight photos have priority questions about discoloration, damage, surface objects or crop identity. A shared provisional grouping link keeps the two PlantDoc photos taken 3 min 58 s apart together during export. Their physical identities remain unresolved. All 31 remain pending independent review. The fresh capture milestone is 0/25. No real new captures, retraining or new accuracy measurement. All 85 automated tests passed. Checked the live empty state and simulated 24- and 25-capture states in Chrome.

### Frozen-feature centroid experiment — 6 December 2026

Fitted four cosine class averages from the existing 475 source training photos after auditing the manifest. The fixed feature extractor and centroid readout export to a separate local ONNX file. No historical field or unverified candidate labels were used for fitting. The candidate got 32/38 on controlled validation, 42/49 on controlled test, and 20/38 on the reused historical field cohort, versus 38/38, 45/49 and 19/38 for source-v2. Field healthy recall changed from 0/8 to 1/8. Changes are descriptive; they do not establish improved performance on fresh plants. Candidate scores have no temperature or conformal calibration. Source-v2 stays live. Reopened the exported model and reproduced the historical confusion matrix. All 79 Python and seven JavaScript tests passed. Paired results are in experiments/source-v2-centroids/comparison.json. Next comparison requires independently labelled field groups.

### Scanner processing speed — 6 December 2026

Measured the local CPU scanner on an Apple M5 Pro. Batching three orientations into one call was slower and was discarded. Kept separate views, set Apple Silicon to up to four inference threads, and removed full-resolution RGB/alpha copies for opaque RGB photos. Other platforms retain a two-thread cap and the thread count can be overridden. Eight interleaved warm comparisons across the 25 original field reference files reduced median server-side processing from 732.93 to 608.96 ms per batch (16.9%). Includes base64 decoding, image preparation, quality checks and inference; excludes browser and network time. On 49 controlled and 57 historical field files, all labels, decisions and rejection reasons matched. All 104 scored inputs had identical reported class probabilities. One file required a retake before scoring, and one exceeded the input size limit. Passed 81 Python and seven JavaScript tests and a live HTTP inference check. No model retraining or accuracy change. Independent field validation remains pending.

### Field evaluation exposure checks — 6 December 2026

The main scanner now commits a local SHA-256 fingerprint before returning a scored prediction. Field collection reveal uses the same record after a first review. Quality-only results and inference failures do not expose a new group. The existing exposure checks now find exact matches scanned before or after collection and exclude linked plants/sessions when exporting verified photos or rechecking splits. Older collection reveal flags remain recognized. Returning to Field collection refreshes the group warning while preserving a draft on the selected photo. Prior main-scanner uploads cannot be reconstructed. Edited copies and undocumented group relationships still require review.

Ran all 86 Python and seven JavaScript tests. An isolated mobile-width Chrome session uploaded a fixture, scanned it, returned to the collection and confirmed both the exposure warning and retained review text. The production server was restarted and reports the source-v2 model connected. No real field photos were added and no new field accuracy was measured.

### 7 December 2026 — field evidence beside scanner results

Each scored result and its exports now show archived field counts for the original top class when the model fingerprint, version and class order match. Uncertain multi-label results request another photo without assuming disease. The live API replay of Healthy · Field 1 produced an early-blight score of 0.7139 and a retake action. Of 26 historical early-blight calls, 9 matched and 6 had healthy reference labels. All 87 Python and 8 JavaScript tests passed. Source-v2 has not been retrained. Independent healthy field captures and label review remain the next accuracy milestone.

### 8 December 2026 — interactive scanner redesign

The scanner opens with four browsable PlantDoc specimens that can be added to the real batch. A field-library shortcut opens the full gallery. Batch counts, a results shortcut and ordered score bars support classroom demos. Checked the add, analyze, results and gallery flow in Chrome at 1360px and 390px widths with real local inference. Passed 87 Python and 8 JavaScript tests. This UI change adds no new model validation. Independent field collection and review remain pending.

### 8 December 2026 — scanner workbench

Replaced the scanner cover with a dark, three-pane workbench. The 25 field references can be filtered, inspected and individually scored alongside the source photograph. A selected scan preserves other pending batch entries. Verified the filter, enlargement, real inference, score display and horizontal fit in Chrome at 1360px and 390px. All 87 Python and 9 JavaScript tests passed. The deployed model and evaluation remain source-v2. Next accuracy milestone is independent field capture and review.

### 8 December 2026 — uploaded leaves in the workbench

Uploads now open in the batch viewer. Compare a selected photo with any of 25 labelled reference photos, or scan it independently. Duplicate uploads reuse the existing batch entry. Tested the upload, reference comparison, selected inference, remaining batch inference and clear actions at desktop and phone widths using two archived fixtures. All 87 Python and 10 JavaScript tests passed. No retraining or new field evaluation. Independent field capture remains pending.

### 10 December 2026 — frozen DINOv2 field comparison

Fitted a class-balanced linear probe on 475 source training photos using frozen DINOv2 ViT-S/14 features. Chose regularization on controlled validation (37/38) before evaluating the historical field cohort. Healthy field recall rose from 0/8 to 3/8. Overall both models got 19/38. Two diseased leaves were called healthy by the candidate (one late blight and one Septoria), versus zero with source-v2. Controlled test rose from 45/49 to 47/49. Reconstructed both field matrices from the 38 saved predictions, checked archive IDs and hashes, and verified all 97 project tests. Candidate readout, protocol and evidence are in experiments/dinov2-small-ridge. Keep source-v2 deployed pending independent field validation and calibration.

### 10 December 2026 — candidate comparison in the app

Research & evidence and the README now compare the deployed MobileNet scanner with the experimental DINOv2 probe. The app reads the saved comparison and checks its baseline fingerprint, class order and historical matrix against the evaluation. Verified the four comparison rows in Chrome at the local evidence URL. Passed 87 Python and 10 JavaScript tests. Independent field evaluation and candidate calibration are pending.

### 10 December 2026 — optional live DINOv2 comparison

The workbench can now score a selected photo with the frozen DINOv2 encoder and trained readout alongside MobileNet. MobileNet supplies the triage action. Verified the live endpoint against the archived predictions for all 25 demo references and the comparison button in Chrome on Healthy · Field 2. All 97 existing tests passed. Independent field evaluation and candidate calibration remain pending.

### Final-review resources for Gamma

Added a whole-project source brief and five interface screenshots in docs/presentation. Captured the model comparison and evaluation in Chrome against the running local app. This documentation update introduces no new measurements.

### 12 December 2026 — walkthrough for teammates

Added the narrated app walkthrough to the presentation resources and linked it from the README. Verified the copy against the original MP4. All 87 Python tests and 10 JavaScript tests passed.
