# Supplementary fixed-mask sensitivity checks

The protected policy is IRH111. Each assessment includes all 390 linked lesions from the same 71 patients. The sixth output defines the initial mask. Reference annotations enter scoring only. No predictions or thresholds were changed.

## Reproduction

Place harm_analysis.py and check_harm.py next to the selector directory. Keep the new CSV files in sensitivity/. The aggregate check uses only this release.

~~~sh
python -I -B check_harm.py
~~~

Recreating the three CSVs requires authorized local inputs and the sealed fit described in selector/README.md. Choose a folder with no existing harm_*.csv files.

~~~sh
python -I -B harm_analysis.py --source LOCAL_INPUT --trained FINAL_FIT --out NEW_OUTPUT
python -I -B check_harm.py --folder NEW_OUTPUT
~~~

## Reading the files

- **harm_intervals.csv** gives target-level proportions. The principal uncertainty calculation resamples 71 patients with replacement, keeps all their targets and recomputes each ratio. It uses percentile limits at 2.5% and 97.5% over 20,000 draws (seed 204). The analysis excludes draws with no eligible target. When no event is observed, every percentile would be zero, so the cluster limits are marked NA. The cp columns are two-sided Clopper–Pearson limits under the simplifying assumption of independent targets. Within-patient correlation makes them sensitivity summaries only. Patient columns instead score whether an eligible patient had at least one such event, with two-sided exact limits under an independent-patient model. These estimands differ. None of the intervals incorporates model selection over the preceding stages.
- **harm_ablation.csv** gives the eight decision configurations per protocol, holding fitted scores fixed. Switches and total losses use 390 targets. Recovery requires new positive overlap after an initial miss. Strict recovery additionally requires precision and recall of at least 0.5 and no intersection with another target outside the intended reference. Large losses require an absolute decrease in Dice greater than 0.05 from the sixth mask. Loss counts cover all targets, the historical list of 270 and the current high-score group (sixth-mask Dice ≥0.8). The last column counts patients with at least one large loss in the full set.
- **harm_losses.csv** lists the nine protocol-specific large losses under IRH111. No patient key, study key, coordinates or scan is supplied. The same two affected targets in five-fold evaluation also appear in reciprocal holdout, so seven distinct targets in five patients are represented. Stratum refers to the evaluated patient’s source group. Tiny, small and larger correspond to <10, 10–49 and ≥50 reference voxels. Changes in true-positive and false-positive voxel counts are final minus initial. The last field counts final foreground voxels assigned to another annotated target outside the index reference. No lobe or laterality labels occur in the analysis metadata.

## Interpretation

Both initial-miss recovery counts are zero under both definitions. The data contain five and four initial misses with an overlapping alternative, respectively. They come from only three patients per protocol. Small denominators and shared development history limit the interpretation of these event rates. The observed switches caused losses greater than 0.05 Dice on 2 of 16 and 7 of 34 switched targets. In reciprocal holdout, five of seven losses occurred on targets below 50 reference voxels. The observed net voxel changes indicate fewer true positives alone for three, more false positives alone for two, and both for two. The physical site of the errors cannot be inferred from the counts.

