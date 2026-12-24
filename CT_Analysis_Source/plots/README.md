# Statistical figures for the longitudinal CT study

Run these commands from the directory that contains `draw.py`. The script uses only the supplied tables. The reference environment used CPython 3.12.9, Matplotlib 3.11.2, NumPy 2.5.4 and PyMuPDF 2.0. The program can run offline once these packages are installed.

```bash
python -m pip install -r requirements.txt
python -B -X utf8 draw.py
```

The default destination is `../Figures` relative to this file. Set the environment variable `CHART_OUTPUT` to write elsewhere. Each run writes four vector PDFs, editable SVGs, PNG previews and `stats_check.json`. Use a fresh directory if you need to preserve earlier renders. The standalone graphs corresponding to panels 1e and 2d are 89 mm and 183 mm wide. They omit CT examples and case letters. Figures 3 and 4 are 183 mm wide. The quantitative panels can be reconstructed without the scans. The reference images use Arial. Liberation Sans and DejaVu Sans serve as fallbacks. Font and library versions can change file hashes and typesetting.

## Data and interpretation

- **Panel 1e. Distinct masks per target.** Each row of `data/distinct_masks.csv` represents a count of unique voxel sets among six prompt policies, with empty predictions retained. The paired labels report patient-grouped five-fold evaluation first and reciprocal holdout of two sampling strata second. Both evaluate the same 390 targets in 71 patients.
- **Panel 2d. Paired changes in Dice.** The historical comparison includes 37 targets in 14 patients. The two columns in `data/paired_dice.csv` are the localization group and the plotted difference in whole-volume Dice, rounded to five decimal places. Each bar is G16 minus 50-step uniGradICON, with the same decoder. Values are sorted independently within each of two groups. Both prompts were within 6 mm of the reference centroid in 26 targets. Only G16 was within 6 mm in 11. The plotted differences retain the direction of every change, including two negative differences below 0.0001 in magnitude. There are 23 gains, one tie and 13 losses. This unlinked distribution cannot support patient-level resampling.
- **Figure 3. The effect of local edits and prompt changes.** Panel a uses `data/correction_safety.csv` and compares each editing policy with its unedited input. Harm is a decrease in Dice exceeding 0.05 among a fixed set of 270 previously high-scoring targets. Edits with unchanged Dice count as neither better nor worse. Panel b uses `data/prompt_transitions.csv` and the policy names in `data/prompt_comparison.csv`. Of the 390 targets, the native prompt had 354 positive overlaps and 36 misses. Panel c uses `data/historical_error_slices.csv`. The slice categories describe the relationship between reference and predicted masks on each axial slice. Percentages are within each error type.
- **Figure 4. Six prompt policies under a common decoder.** The inputs in `data/prompt_comparison.csv` summarize all 390 targets, including 172 small targets containing 10–49 reference voxels. A miss is either an empty prediction or a nonempty mask disjoint from the reference. Shared rows have identical summaries in both evaluations. The legacy affine baseline differs from the 50-step comparator in Figure 2.

In Figures 3a and 4 the reported differences and 95% intervals refer to the mean of within-patient Dice differences, with 20,000 whole-patient bootstrap samples. The tables supply these estimates. They do not contain patient keys or linked observations for recomputing the bootstrap. The script redraws the figures and checks denominators, totals, labels, text bounds, embedded PDF fonts and vector output. The package contains no scans, masks, coordinates or patient identifiers.

## Checks

Keep Python assertions enabled. The program verifies that the 37 differences preserve their group order and sign counts, that each count distribution totals 390, and that misses under each prompt equal native misses plus overlaps lost minus overlaps recovered. It also checks that the two voxel totals equal the sums of their slice categories. The JSON record includes SHA-256 digests of the six CSV files and the rendered PDFs and SVGs.