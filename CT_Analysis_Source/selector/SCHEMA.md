# Input contract

All CSV files use UTF-8, a header and comma separators. All NPZ archives store numeric arrays with pickling disabled. Use pseudonymous, nonnumeric patient and target keys unique within the export. Keep scan-level, target-level and fitted files in approved storage. `synthetic.py` creates a complete artificial example.

## Geometry

Use one axis-aligned follow-up grid per patient. Reorient images consistently before export. Each mask is a unique set of integer voxel indices in XYZ column order, sorted by Z, then Y, then X. Use little-endian signed 64-bit integers, shape (N, 3), including shape (0, 3) for an empty set. Each index must be between 0 and 9,999 inclusive. Physical position in millimeters equals origin plus index times positive spacing, with no half-voxel offset. The sparse index format does not encode an arbitrary direction matrix.

## Training inputs

| File | Fields or keys | Meaning |
|---|---|---|
| `baseline.csv` | `k,bx,by,bz` | One supplied baseline centroid per lesion in the baseline physical frame. The code uses within-scan distances. |
| `prompts.csv` | `tag,k,patient,role,arm,n,xyz_sha256,ox,oy,oz,sx,sy,sz,x,y,z,cx,cy,cz` | One binding per lesion, split and arm. `o` denotes native origin, `s` spacing, bare XYZ the follow-up prompt and `c` the foreground centroid in millimeters. Use the prompt for the empty-mask centroid. `n` is the foreground voxel count. |
| `coords.npz` | One sparse array per unique mask hash | Compute `xyz_sha256` from the C-order raw bytes of each canonical XYZ array. Hashes identify the coordinate list only. The grid and patient information come from the binding. |
| `{fold}_train_oof.csv` | `k,arm,dice` | Six observed outcomes for each inner out-of-fold training target for that outer fold. Each Dice is computed against the intended follow-up instance. |
| `{fold}_cal.csv` | `k,arm,dice` | Six observed outcomes for each disjoint calibration target. Only the selected arm's zero-overlap event enters review calibration. |

Each target occurs once per arm in every outer split. Preserve the fixed order of the three archived prompt sources, then the three regenerated sources. Arm codes are 0–5. Arm 5 is the incumbent. Within each target identical foreground sets contribute one vote, retaining the last occurrence. Empty outputs remain in the denominator. Every patient contributes all their targets together.

Use folds `0` to `4` for patient-grouped cross-validation and folds `A`, `B` for reciprocal validation. In fold `A`, stratum A is the evaluation set. A patient is in the test role exactly once per validation protocol. The tag concatenates the outer fold, an underscore and the inner holdout index (0, 1 or 2) for `train_oof`, or −1 written as ASCII `-1` for `cal` and `test`. For example, `A_-1` denotes calibration or test inputs in the fold evaluating stratum A. Never reuse a patient's fitted training predictions in place of inner holdouts. The code verifies consistency of supplied split roles. It cannot prove how an external model produced an imported mask.

The estimated scores use one training partition at a time. Only files for the current fold supply training responses to that fold. Archive checksums cover all fitting inputs. There is no supervised score for a test row in its own fold. In the study, 390 targets × 7 splits × 6 arms yielded 16,380 bindings.

## Evaluation-only inputs

| File | Fields or keys | Meaning |
|---|---|---|
| `subgroups.csv` | `k,group,high` | Fixed stratum A/B and binary membership in the prespecified historical high-score list. |
| `reference.npz` | `{k}`, `scan_{patient}` | One nonempty target reference and the union of all annotated foreground in the scan, including other instances. |
| `historical.npz` | `five_{k}` and `cross_{k}` | Optional. Separately generated historical predictions for every target in both protocols. |

Each NPZ key refers to a sparse XYZ array. Keep the evaluation files inaccessible to training. Evaluation confirms hashes of input proposal files and predictions before opening the references. This check detects accidental changes and does not replace access controls. The evaluation script produces aggregate tables. Its intermediate per-target and feature arrays remain sensitive and must not be added to a public release.
