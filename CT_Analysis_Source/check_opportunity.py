"""Check S8 denominators and the post hoc interval among patients with an alternative.
Run from an unpacked archive with python -I -B check_opportunity.py.
The two evaluations use the same patients. Never pool their counts.
"""
from pathlib import Path
import csv
import json

def check(path):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["protocol"], r["outcome"]): r for r in csv.DictReader(f)}
    result = {}
    for mode in ["five", "cross"]:
        def count(key, field="targets_with_event"):
            return int(rows[mode, key][field])
        a = "Any overlap available / initial misses"
        n = count(a, "patients_with_event")
        m = count("Initial miss / all")
        z = count("Shared miss / initial misses")
        k = count("Recovery / initial misses", "patients_with_event")
        # With zero recoveries overall, the subset also has zero.
        # Otherwise a cross-tabulation would be needed.
        assert m == z + count(a) and k == 0 and count("Recovery / initial misses") == 0
        assert count("Initial miss / all", "targets_eligible") == 390
        assert count("Initial miss / all", "patients_eligible") == 71
        assert n == 3
        hi = 1 - (0.05 / 2) ** (1 / n)
        s = count("Switch / all")
        d = count("Large loss / switched")
        assert s == count("Large loss / switched", "targets_eligible")
        assert d == count("Large loss / all")
        assert (m, z, s, d) == dict(five=(17,12,16,2), cross=(15,11,34,7))[mode]
        result[mode] = dict(misses=m, shared=z, opportunities=m-z,
            patients_with_opportunity=n, patients_with_recovery=k,
            exact_two_sided_95=[0, hi], switches=s, large_losses=d,
            loss_per_switch=d/s, loss_per_lesion=d/390)
    return result

if __name__ == "__main__":
    print(json.dumps(check(Path(__file__).resolve().parent / "sensitivity" / "harm_intervals.csv"), indent=2))

