# Relevance annotation guidelines

Use these rules for every query/job pair. Judge the job against the query's stated
title, skills, location, work arrangement, experience, and employment constraints.
Use the query text and the complete job description where available. Do not use
which retrieval method found the job, its rank, or another annotator's label.

| Grade | Meaning | Guidance |
|---|---|---|
| 2 | Highly relevant | The posting is a strong match for the central role or intent and satisfies the main explicit constraints. |
| 1 | Partially relevant | The posting has a meaningful connection to the role or intent, but misses or conflicts with an important constraint. |
| 0 | Not relevant | The role or intent is materially different, or the posting does not provide enough evidence of a meaningful match. |

Use only grades `0`, `1`, or `2`. Base judgments on evidence in the posting;
do not infer unstated qualifications or treat a shared generic word as sufficient
relevance. For ambiguous records, apply the same evidence standard and record the
case for later discussion rather than coordinating labels during independent
annotation.

## Independent agreement procedure

1. Finish the primary annotation pool and preserve its CSV as the primary labels.
2. Run `python scripts/annotation_agreement.py --create-sample` to create a
   reproducible, blank sample containing 20% of unique query/job pairs (rounded
   up, seed 42 by default). The script refuses to overwrite an existing sample.
3. Give the separate sample to a second annotator without the method source map or
   primary grades. They label it independently using these guidelines.
4. Keep the second annotator's CSV separate. Compare it with the completed primary
   pool using `python scripts/annotation_agreement.py --compare path/to/second.csv`.
   Cohen's kappa is reported only for pairs judged by both annotators; no agreement
   value should be reported until actual independent labels exist.

The current pool's judgments are incomplete. Do not present agreement or retrieval
quality metrics as final until the primary pool and the double-annotation sample
have been completed and checked.
