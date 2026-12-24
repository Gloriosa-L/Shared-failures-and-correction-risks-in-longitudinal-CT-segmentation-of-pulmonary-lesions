"""Secondary analyses of precomputed, sealed mask selections.

Run from the analysis package with --source LOCAL_INPUT --trained FINAL_FIT --out OUTPUT.
All rows are descriptive. The unit for cluster resampling is the patient.
No source key, image, centroid, raw volume or patient identifier is exported.
"""
from pathlib import Path
import argparse
import sys


def compute(scores, diagnostics):
    from scipy.stats import binomtest
    import numpy as np
    import pandas as pd

    intervals, ablations, profiles = [], [], []
    for mode in ('five', 'cross'):
        sm = scores.loc[scores['mode'].eq(mode)]
        d = diagnostics.loc[diagnostics['mode'].eq(mode)].sort_values(['patient', 'k']).set_index('k')
        ids = sorted(d.patient.unique())
        n_patients = len(ids)
        assert d.index.is_unique and n_patients == 71 and len(d) == 390
        def pick(method):
            x = sm.loc[sm.method.eq(method)].set_index('k').loc[d.index]
            assert x.patient.equals(d.patient)
            return x
        original, guarded = pick('unchanged'), pick('IRH111')
        any_target = d.ref.gt(0)
        missed = d.base_miss.eq(1)
        shared = missed & d.any_hit.eq(0)
        high = d.high.eq(1)
        current = original.dice.ge(.8)
        changed = guarded.change.eq(1)
        losses = guarded.any_large_loss.eq(1)
        assert (losses == (guarded.dice < original.dice - 0.05 - 1e-12)).all()
        assert any_target.all() and high.sum() == 270
        assert missed.equals(original.zero.eq(1))
        assert (~losses | changed).all()
        counts = np.random.default_rng(204).multinomial(n_patients, np.full(n_patients, 1. / n_patients), size=20000).astype(float)

        def describe(outcome, event, eligible):
            assert event.index.equals(d.index) and eligible.index.equals(d.index)
            assert (~event | eligible).all()
            z = pd.concat([event, eligible], axis=1).groupby(d.patient).sum().reindex(ids).to_numpy()
            k, n = map(int,z.sum(axis=0))
            kp, npat = map(int,(z>0).sum(axis=0))
            assert n>0 and npat>0
            num, den = (counts @ z).T
            draw = den>0
            # With zero events, a percentile interval collapses to zero. Suppress both
            # endpoints rather than imply evidence of zero risk.
            limits = np.quantile(num[draw]/den[draw],[.025,.975]) if 0<k<n else (None,None)
            naive = binomtest(k,n).proportion_ci(.95,method='exact')
            pat = binomtest(kp,npat).proportion_ci(.95,method='exact')
            intervals.append(dict(protocol=mode,outcome=outcome,targets_with_event=k,targets_eligible=n,
                rate=k/n,cluster_low=limits[0],cluster_high=limits[1],valid_draws=int(draw.sum()),
                cp_low=naive.low,cp_high=naive.high,patients_with_event=kp,patients_eligible=npat,
                patient_any_rate=kp/npat,patient_cp_low=pat.low,patient_cp_high=pat.high))

        describe('Initial miss / all',missed,any_target)
        describe('Shared miss / all',shared,any_target)
        describe('Shared miss / initial misses',shared,missed)
        describe('Any overlap available / initial misses',missed & ~shared,missed)
        describe('Switch / all',changed,any_target)
        describe('Recovery / initial misses',guarded.rescue.eq(1),missed)
        describe('Strict recovery / initial misses',guarded.overlap_recall_precision50.eq(1),missed)
        describe('New miss / initially overlapping',guarded.newzero.eq(1),~missed)
        describe('Large loss / all',losses,any_target)
        describe('Large loss / historical high',losses & high,high)
        describe('Large loss / current high',losses & current,current)
        describe('Large loss / switched',losses,changed)
        for i in range(8):
            method=f'IRH{i:03b}'
            g=pick(method)
            assert ((g.rescue==1) == (missed & g.zero.eq(0))).all()
            assert ((g.newzero==1) == (~missed & g.zero.eq(1))).all()
            assert g.zero.sum()==missed.sum()+g.newzero.sum()-g.rescue.sum()
            assert g.overlap_recall_precision50.le(g.rescue).all()
            ablations.append(dict(protocol=mode,method=method,switched=int(g.change.sum()),
                initial_misses=int(missed.sum()),recovered=int(g.rescue.sum()),strict=int(g.overlap_recall_precision50.sum()),
                new_misses=int(g.newzero.sum()),loss_all=int(g.any_large_loss.sum()),
                loss_270=int(g.harm.sum()),loss_current=int(g.current_high_loss.sum()),
                current_n=int(current.sum()),loss_in_people=int(g.loc[g.any_large_loss.eq(1),'patient'].nunique())))
        ordered=guarded.loc[losses].copy()
        ordered['delta']=ordered.dice-original.loc[losses,'dice']
        for key, row in ordered.sort_values(['group','ref','delta']).iterrows():
            before=original.loc[key]
            r=int(row.ref)
            tag='Tiny' if r<10 else ('Small' if r<50 else 'Larger')
            profiles.append(dict(protocol=mode,stratum=row.group,size=tag,ref_voxels=r,historical_high=int(row.high),
                current_high=int(before.dice>=.8),initial_dice=float(before.dice),final_dice=float(row.dice),
                change=float(row.delta),tp_change=int(row.tp-before.tp),
                fp_change=int((row.n-row.tp)-(before.n-before.tp)),other_target_voxels=int(row.other)))
    return {'intervals':pd.DataFrame(intervals),'ablation':pd.DataFrame(ablations),'losses':pd.DataFrame(profiles)}


def main(source, trained, out, selector):
    sys.path.insert(0,str(selector.resolve()))
    from evaluate import remeasure
    scores, diagnostic, _ = remeasure(source, trained)
    tables = compute(scores, diagnostic)
    out.mkdir(exist_ok=True,parents=True)
    for stem, t in tables.items():
        with (out/('harm_'+stem+'.csv')).open('x',encoding='utf8',newline='') as f:
            t.to_csv(f,index=False,float_format='%.15g',na_rep='NA')
        print(t.to_string(index=False))
    h=scores[(scores.method=='IRH111') & (scores.any_large_loss==1)]
    print('Distinct targets with harm in either assessment:',h.k.nunique())
    print('Distinct patients with harm in either assessment:',h.patient.nunique())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','trained','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--selector',type=Path,default=Path(__file__).resolve().parent/'selector')
    main(**vars(p.parse_args()))

