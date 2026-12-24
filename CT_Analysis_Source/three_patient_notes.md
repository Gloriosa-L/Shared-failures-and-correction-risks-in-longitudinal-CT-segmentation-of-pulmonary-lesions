# Influence of three previously flagged patients on fixed-output evaluation

Main analysis and sensitivity analysis use the same prediction files. The main analysis retains all 390 lesions from 71 patients in each protocol. The post hoc sensitivity removes 43 targets from three patients from scoring only, leaving 347 lesions from 68 patients. A prior trigger applied to four targets, but all lesions of these patients were omitted together. Neither model training nor calibration was repeated.

## Interpretation

- The historical composite (3C) and the sixth mask serve as unchanged references, so their change, loss and recovery columns are zero by construction. The protected selector (IRH111) is compared with its own sixth mask. The net-benefit and budgeted editing policies each start from the separate Smooth50 mask. Comparisons of absolute levels across these pipelines mix starting-mask and correction effects.
- The original six-input selector retained its original patient partitions. In the two later editing policies the three patients contributed only to their assigned outer evaluations. Their other assignments were withheld from fitting and calibration. This analysis varies the cases contributing to summary scores. It cannot estimate the effect of fitting these policies with versus without the three patients.
- The omitted patients account for both historical 3C misses. Their omission changes the number of observed 3C misses to zero through case selection. It does not repair either segmentation.
- Under protected switching, patient-weighted Dice differences in the 68-patient subset were +0.00105 (95% interval −0.00045 to +0.00298) and +0.00250 (−0.00029 to +0.00594) in five folds and reciprocal holdout. No initial misses were restored in either protocol (0/13 and 0/11). The two evaluations involve the same patients.
- For net-benefit editing, overlap recoveries decreased from two to one in five folds and from one to zero in holdout. None met the strict criterion. Budgeted editing produced no recoveries in either analysis.

## Fields in the aggregate CSV

The protocol and evaluation set identify five-fold or pooled reciprocal holdout and full or reduced sample, respectively. The input and output Dice columns first average targets equally and then weight each patient equally after averaging their lesions. Delta averages output minus input over patients. Percentile limits use 20,000 whole-patient bootstrap draws (NumPy default_rng, seed 204) for the same fixed outputs. All targets including empty predictions and positive-to-zero transitions contribute to these means.

Changes are counted relative to each policy's own starting mask. Misses include empty outputs and nonempty outputs without reference overlap. Restored denotes zero-to-positive transitions. Strict restoration additionally requires precision and recall each at least 0.5 and no intersection with another target. In these five policies no restored target met both precision and recall thresholds, so none could meet all three criteria. Loss counts output Dice lower by more than 0.05 relative to the starting mask. High loss counts these events among historically high-scoring targets. The fixed list has 270 targets in the full analysis and 241 targets in the subset.

## Reproduction

Use Python 3.12 with NumPy and pandas installed, keeping assertions enabled. The input roots must come from the scored archives. They are intentionally omitted from this aggregate release.

~~~sh
python -I -B three_patient_sensitivity.py --archive SCORED_ARCHIVE --fit SELECTOR_FILES --out NEW_OUTPUT_FOLDER
~~~

- SCORED_ARCHIVE contains H_replay/roles.csv and prepared.json, H_replay/targets.csv, K/assess/targets.csv, X_check/roles.csv, impact204/targets.csv, final_stats/receipt.json, joined.csv and tables.csv.
- SELECTOR_FILES contains local_input/prompts.csv, local_input/subgroups.csv, final_fit/seal.json and final_fit/predictions.csv.
- The script checks archived role assignments and file hashes, matches the fixed selector to its original choices and scores, verifies the two editing policies against their archived rows, and checks full-cohort results against the original summary. Outputs contain only aggregate statistics and checksums.

