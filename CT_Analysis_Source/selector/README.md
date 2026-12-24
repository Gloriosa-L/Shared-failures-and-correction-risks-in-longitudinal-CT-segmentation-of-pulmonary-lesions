# Post-decoding selection in longitudinal CT

This research companion trains and evaluates the six-mask selector reported in the paired study of longitudinal CT tracking. It covers candidate redundancy, recoverability, the protected switch, a separate review alarm, the full eight-cell decision ablation and a comparison against an archived pipeline. The unit of inference is a supplied lesion. Statistical comparisons average lesion scores within each patient first.

## Start here

Use a fresh Python 3.12 environment. The study replay used CPython 3.12.9 and the pinned packages below. No GPU or internet access is required once dependencies are installed. Keep assertions enabled. Run from this directory.

~~~sh
python -m pip install -r requirements.txt
python -I -B check_results.py
python -I -B test_selector.py
~~~

The first check verifies file hashes, count identities, factorial arithmetic, exact tests and paired point estimates in the published aggregates. The tests exercise training and evaluation on synthetic geometric masks, including empty masks, exact duplicates and wrong-instance predictions. Neither command requires patient data.

For an inspectable synthetic run, choose three new directories outside the code folder.

~~~sh
python -I -B synthetic.py ../toy-input
python -I -B train.py ../toy-input ../toy-fit
python -I -B evaluate.py ../toy-input ../toy-fit ../toy-output
~~~

The synthetic run illustrates the interface. Its scores have no clinical meaning. Every run requires new output directories. The training command writes seven JSON model files, head scores, learning traces, decision and alarm parameters, sealed predictions, and checksums. The evaluation command verifies that seal before reading follow-up references. Keep all case-level files local.

## Replaying an authorized study export

The original six decoded foreground sets, fold assignments, historical outputs, weights, images, per-patient measurements and follow-up labels are excluded. A download of the source CT collection alone does not reconstruct the study-specific prompts, partitions or prior fitted models. This release begins at decoded candidate masks and does not retrain the prompt generators, reproduce CT-to-mask inference or regenerate every exploratory experiment in the article. [SCHEMA.md](SCHEMA.md) defines the normalized input files. With a matching, separately authorized export including the historical masks, run:

~~~sh
python -I -B train.py ../study-input ../study-fit
python -I -B evaluate.py ../study-input ../study-fit ../study-output
python -I -B check_results.py ../study-output
~~~

The final command compares every cell of all five aggregate CSVs to the supplied study results. An unrelated cohort or the synthetic fixture should produce different results. The synthetic run omits the optional historical comparison.

## What was verified

We refitted 35 supervised heads from 16,380 existing mask-role bindings for 390 targets in 71 patients. These are bindings to decoded inputs, not 16,380 distinct neural-network calls. We repeated the refit and obtained byte-identical score and decision CSVs. All 7,020 arm selections and review decisions matched the archived records. The largest absolute discrepancy over 6,774 rows of five head scores was below 6 × 10⁻¹⁷. [The verification receipt](expected/aggregate_audit.json) records matched fields and numerical discrepancies.

| Assessment | Distinct masks per target | Initial misses | All six missed | Changed | Recovered | Mean paired Dice change [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Patient-grouped five-fold | 2.905 | 17 | 12 | 16 | 0 | +0.00110 [−0.00035, +0.00300] |
| Reciprocal stratum holdout | 2.913 | 15 | 11 | 34 | 0 | +0.00230 [−0.00040, +0.00557] |

Both analyses reuse the same 71 development patients. A shared miss means that no candidate has any voxel in common with the intended reference. On the remaining five and four misses respectively, support or occupancy constraints blocked two and one. Utility blocked the remaining three in each assessment. Neither analysis established a reliable gain for the protected selector. The absolute historical pipeline scores come from separate masks with different upstream processing. They cannot be attributed to a decision rule applied to the six proposals.

## Algorithm and interpretation

- `selector.py` computes 28 absolute descriptors and 66 comparative descriptors, removes duplicate votes, fits five cost-reweighted tree ensembles and calibrates review scores on a reserved subset. Each head fits 50 residual trees with patient weighting. Quality and positive benefit are recorded as diagnostic heads. Estimated gain and loss risk drive switching. Predicted failure drives review.
- `train.py` compares the incumbent with distinct nonempty alternatives. The three letters in `IRH111` indicate competing-target occupancy, within-target spatial support and harm penalty. A one enables that check. The protected switch requires utility above 0.03 after subtracting half the predicted harm. The other seven policies toggle checks without retraining. `unchanged` always uses the sixth mask. A review flag cannot alter the selected segmentation.
- `evaluate.py` measures Dice against the intended follow-up instance. An empty mask and a nonempty prediction with zero intersection both score zero. A rescue requires recovery of positive overlap. A second criterion requires recall and precision each at least 0.5 and no overlap with other annotated instances. Reference-assisted maxima are computed here only.
- `expected/metrics.csv` reports lesion-weighted mean Dice in `mean` and the mean of within-person Dice in `patient`. Small and tiny strata use reference counts 10–49 and 1–9 voxels. `harm` counts losses over 0.05 on the fixed 270-lesion historical list. `current_high_loss` uses incumbent Dice at least 0.8. `any_large_loss` uses all lesions. Blank cells indicate inapplicable measurements. Alarm FN, FP and Brier refer to nonempty outputs. Empty outputs always trigger review.
- `expected/coverage.csv` distinguishes absence of any successful mask, inadmissible alternatives and low utility. `best_whole` picks a whole mask using the answer. `best_disagreement` assigns the correct label wherever candidates disagree and keeps all unanimous labels. These are descriptive ceilings for two restricted action spaces.
- `expected/arms.csv` reports the six fixed inputs separately. `expected/paired.csv` gives conditional percentile intervals over 20,000 bootstrap samples of patients for fixed predictions, exact two-sided sign tests, leave-one-patient-out ranges and exact McNemar tests on whether a patient had any zero-overlap lesion.
- `expected/factorial.csv` includes main effects, differences of differences, the three-way interaction and the protected switch against keeping the incumbent. Main effects average over the other toggles. Holm adjustment covers all 16 sign tests across both assessments. Bootstrap intervals are marginal. Predictions stay fixed during resampling.

The development sample and historical source exposure limit generalization. Pretraining overlap with the decoder remains unresolved. The released statistics support a study of failure mechanisms. They do not establish clinical efficacy or an independent external validation. See [NOTICE.md](NOTICE.md) for source attribution and usage limits.
