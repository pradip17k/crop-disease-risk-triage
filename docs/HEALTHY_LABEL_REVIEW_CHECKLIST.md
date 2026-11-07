# Healthy-label and grouping review

Adapted from the supplied healthy_label_review_checklist.md on 7 November 2026.

## Review ledger

Use data/field-development/review-v1/candidates.csv as the single decision ledger. It contains726 candidate representatives, including214 healthy-labelled images (31 natural-background,183 staged/plain). Its version sidecar records counts by dataset source, class and visible domain. The separate40-image expansion and previously quarantined images remain outside this candidate ledger.

Do not replace source with lab/field: source identifies the publisher dataset; domain records natural_background or staged_plain. Collection on a farm does not imply a natural-background photograph.

## Check each healthy-labelled image

- Record image ID and SHA-256; confirm tomato species and inspect the full-resolution photograph.
- Record visible spots, discoloration, curling, injury or blur as observations. Absence of visible symptoms does not establish absence of early disease; visual inspection cannot confirm pathogen identity.
- Consult original publisher/source context and any available expert annotation. A filename, model prediction or confident visual guess is insufficient evidence for a new disease label.
- Record background separately from label. A plain-background healthy leaf can be useful controlled/staged data, but does not count toward natural-field quotas.
- Record plant, session and site identifiers only when backed by provenance. File download dates and folder names are not physical capture dates or independent plants.
- Record reviewed duplicate/capture relationships. Different photographs may still show the same plant. Related views can be kept in one group; not every repeated view requires permanent deletion.

## Decisions

- keep: supported by stated review evidence; retain the publisher label and record residual uncertainty.
- flag: uncertain species, condition, source conflict or capture provenance. Keep quarantined.
- drop: documented exclusion reason. Preserve the original file and audit history.
- relabel: proposal only until independent source/expert evidence supports the replacement. Record original label, proposed label, evidence, reviewer and date in a separate amendment. Do not move files or alter labels silently.

Only keep rows with approved grouping and overlap review are accepted by the splitter. Mixed pending/flagged/dropped rows intentionally block it; produce an explicitly versioned approved subset with recorded exclusions when the review is complete.

## Capture grouping sign-off

Fill plant_id/session_id/site_id using stable IDs within a dataset source. If none is available, keep grouping_review pending. A physical_capture_group may instead encode a documented conservative collection-level unit; explain its basis in grouping_evidence. Do not call it an independently identified plant. A coarse group may make the planned six-role split infeasible; that is a data limitation, not a reason to split the group.

The splitter joins rows sharing ANY plant, session, site, physical group, reviewed scene, cross-source group, image hash or image path. A plant across sessions and different plants within one session remain together. cross_source_group records reviewed relationships between publisher datasets.

Review all original scene-component members when approving a representative. Do not override propagated prior-overlap or label-conflict exclusions. Confirm checks against all prior source/field/reference/user cohorts before overlap_review=approved.

## Batch sign-off

- Record reviewer and review_date for every decision; fill label_evidence and grouping_evidence.
- Seek a second reviewer for all flagged cases and a preselected random sample of at least10% of kept healthy candidates. This is a review target, not a completed check or statistical validation claim.
- Record actual class/source/domain counts and independent/conservative group counts.
- Confirm enough natural-background healthy groups for each intended role; existing targets remain unachieved.
- Preserve all six roles: train, validation, temperature, conformal, policy, test. Final test must contain natural-background images only and remain unused for model selection or tuning.

No retraining or sealed-test claim follows merely from completing a CSV template.
