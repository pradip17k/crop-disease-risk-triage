# Supplied grouping/split files — review and adaptation

Reviewed7 November2026. Supplied artifacts are design input; their reported4 passing/1 skipped synthetic tests were not rerun or treated as validation of our images. No pandas/scikit-learn/pytest installation was needed.

## Changes needed

- Three train/val/test roles omit separate temperature, conformal and policy data. Our adaptation retains all six established roles.
- Generic lab/field source values would erase publisher provenance and misclassify farm-collected plain-background leaves. Keep source and visible domain separate.
- source+session+plant concatenation allows different plants from the same session, or one plant across sessions, to separate. Union shared identifiers transitively instead.
- Missing group IDs must not silently become source:na:na or image-level identities. Explicit evidence and review approval are required; coarse collection groups need documented limitations.
- The original stratified-fold proportions approximate image distributions; they cannot promise quotas or independent group counts. Our deterministic hash assignment checks all-class coverage in every role and configured field quotas, and fails if inadequate. It does not search seeds to satisfy results or claim optimal stratification.
- Mixed-domain capture components are never sent to the field-only final test. All components stay whole.
- Exact hash/path aliases and reviewed cross-source links are joined. Final audit rechecks file hashes and prevents overwriting frozen output.
- Healthy status cannot be confirmed merely by absence of visible symptoms; visual symptoms do not justify automatic disease relabelling. Checklist decisions require evidence and quarantine uncertain cases.

## Commands

The review queue already exists; the builder refuses to overwrite it:

```sh
.venv/bin/python -m ml.field_review_manifest data/field-development/background-review/consolidated-review.csv data/field-development/review-v1/candidates.csv
```

Once a separately versioned approved subset exists, the split command is:

```sh
.venv/bin/python -m ml.make_field_splits reviewed-approved.csv frozen-splits.csv --root data
```

Running this on the current726-row review queue failed as intended: missing provenance/review evidence. No split file was written. All50 project tests pass; tests exercise six roles, field-only test, row-order invariance, transitive session/plant and cross-source grouping, leakage detection, sparse/quota failures and rejection of the actual pending data.

## Current evidence

Dataset version review-0bba5f3c907bfb68:726 representatives,214 healthy-labelled (31 natural-background,183 staged/plain). All726 local file checksums verified.117 images expose top-level EXIF entries;67 have candidate top-level date values. This is not exhaustive nested-EXIF extraction and dates do not establish independence; no physical IDs were inferred. New40-image healthy expansion remains separate and quarantined.

Review implementation cannot establish real-world plant/session identities or independently validate diagnoses. Those remain unfinished. The current field score alone does not prove leakage occurred or that model architecture is irrelevant.

## Supplied artifact hashes

{
  "make_splits (1).py": "8b449eac18b757159d3a7ef57212dce87ae909ca21c06e6d9288ea66966ab04b",
  "test_splits.py": "e65528443a083847bfee63628c817084b4b48b09b08c416bbc85b0bcfa22aaae",
  "healthy_label_review_checklist.md": "32eaa7301e42e88b934577d98bdc9a5e07fd291e362a12a68b0d076c129b9546"
}
