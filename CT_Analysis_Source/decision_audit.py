"""Audit a sealed post-decoding selector. Requires no new model calls.
Use the same authorized --source and --trained directories as selector/evaluate.py.
The two output files contain only aggregate counts. Reference labels describe
the frozen decisions; they do not determine the selected mask.
"""
import argparse,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
def limits(success,n):
    return (float(beta.ppf(.025,success,n-success+1)) if success else 0.,
            float(beta.ppf(.975,success+1,n-success)) if success<n else 1.)
def run(source,trained,out,selector):
    if not __debug__: raise RuntimeError('Enable assertions')
    sys.path.insert(0,str(selector))
    from evaluate import remeasure
    # remeasure checks the SHA256 digests and performs independent voxel scoring.
    scores,diag,arms=remeasure(source,trained)
    selected=scores.loc[scores.method.eq('IRH111')].copy()
    start=scores.loc[scores.method.eq('unchanged')].set_index(['mode','k'])
    selected=selected.join(start[['zero','dice','empty']].add_prefix('initial_'),on=['mode','k'],validate='1:1')
    out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for p,df in selected.groupby('mode',sort=False):
        assert len(df)==390 and df.patient.nunique()==71
        for name,sub in [('Missed',df[df.initial_zero==1]),('Overlapping',df[df.initial_zero==0]),('All',df)]:
            altered=sub[sub.change==1]
            loss=(sub.dice-sub.initial_dice) < -0.05-1e-12
            assert sub.loc[sub.change==0,'any_large_loss'].sum()==0
            assert loss.sum()==sub.any_large_loss.sum()
            assert len(sub)==sub.k.nunique()
            summary.append(dict(protocol=p,initial=name,targets=len(sub),patients=sub.patient.nunique(),switched=int(sub.change.sum()),
                switched_patients=altered.patient.nunique(),improved=int((altered.dice>altered.initial_dice+1e-12).sum()),
                tied=int((abs(altered.dice-altered.initial_dice)<=1e-12).sum()),worse=int((altered.dice<altered.initial_dice-1e-12).sum()),
                recovered=int(sub.rescue.sum()),strict=int(sub.overlap_recall_precision50.sum()),new_misses=int(sub.newzero.sum()),
                losses=int(loss.sum()),loss_high=int(sub.harm.sum()),patient_recoveries=int(sub.groupby('patient').rescue.max().sum())))
    tab=pd.DataFrame(summary)
    assert (tab.switched==tab.improved+tab.tied+tab.worse).all()
    print(tab.to_string(index=False))
    tab.to_csv(out/'status.csv',index=False)
    heads=pd.read_csv(trained/'heads.csv',dtype={'k':str})
    from train import inputs
    x,_=inputs(source)
    x=x[x.role=='test']
    heads=heads.merge(x[['tag','k','arm','mode']],on=['tag','k','arm'],how='inner',validate='1:1',suffixes=('_saved',''))
    keys=['mode','k','arm']
    ar=arms.merge(heads[keys+['active','rival','prior','share','gain','harm']],on=keys,how='left',validate='1:1')
    assert not ar[keys+['active','rival','prior','share','gain','harm']].isna().any().any()
    assert len(ar)==4680
    frozen=pd.read_csv(trained/'predictions.csv',dtype={'k':str})
    look=frozen.set_index(['mode','k','method']).pick
    events=[]
    for (p,k),g in ar.groupby(['mode','k']):
        g=g.sort_values('arm')
        assert list(g.arm)==list(range(6))
        base=g.iloc[-1]
        active=g.active & (g.n>0) & (g.arm!=5)
        rival=g.rival<=max(0.5,base.rival)
        support=(g.share>0)&((g.prior>0)|(base.n==0)|(g.share>0.5))
        net=g.gain-0.5*g.harm
        for i in range(8):
            rule=format(i,'03b')
            valid=active & (rival if rule[0]=='1' else True) & (support if rule[1]=='1' else True)
            score=(net if rule[2]=='1' else g.gain).where(valid,-np.inf)
            choice=int(score.values.argmax()) if score.max()>0.03 else 5
            assert choice==look.loc[p,k,'IRH'+rule],(p,rule)
        if base.tp>0: continue
        hit=active & (g.tp>0)
        assert hit.any()==(g.tp>0).any()
        keep=hit & rival & support
        eligible=(keep & (net>0.03)).any()
        assert not eligible
        if not hit.any():stage='shared'
        elif not keep.any():
            if not (hit & rival).any() and not (hit & support).any():stage='both_checks'
            elif not (hit & rival).any():stage='rival_only'
            elif not (hit & support).any():stage='support_only'
            else:stage='different_checks'
        elif not (keep & (g.gain>0.03)).any(): stage='low_gain'
        else:stage='harm_penalty'
        if stage=='support_only':
            assert not (hit & (g.share>0)).any()
            assert (g.loc[hit,'gain']<0).all()
        if stage=='harm_penalty':
            assert hit.iloc[int(look.loc[p,k,'IRH110'])]
        if choice!=5:
            assert stage=='shared'
            print('Switch from missed initial: original and selected voxels',base.n,g.iloc[choice].n)
        events.append(dict(protocol=p,category=stage,targets=1,overlap_masks=int(hit.sum()),eligible_masks=int(keep.sum()),
                           missed_empty=int(base.n==0),switches=int(choice!=5),patients=base.patient))
    # Count strict alternatives after deduplication using original coordinate sets.
    from evaluate import voxels
    with np.load(source/'reference.npz',allow_pickle=False) as z:
        masks={k:voxels(z[k]) for k in z.files}
    with np.load(source/'coords.npz',allow_pickle=False) as z:
        coords={k:voxels(z[k]) for k in set(x.xyz_sha256)}
    missed=diag[diag.base_miss==1].sort_values(['mode','k'])
    assert len(events)==len(missed)
    ordered=x.groupby(['mode','k'])
    for event,key in zip(events,missed.itertuples()):
        assert key.mode==event['protocol'] and key.patient==event['patients']
        proposed={coords[h] for h in ordered.get_group((key.mode,key.k)).xyz_sha256}
        target=masks[key.k]
        others=masks['scan_'+key.patient]-target
        positive=[a for a in proposed if len(a&target)]
        assert len(positive)==event['overlap_masks']
        assert int(bool(event['eligible_masks']))==key.good_supported
        event['with_strict']=int(any(2*len(a&target)>=max(len(a),len(target)) and not a&others for a in positive))
    ledger=pd.DataFrame(events)
    counts=[]
    for p in ['five','cross']:
        a=ledger[ledger.protocol.eq(p)]
        low,hi=limits(0,a.patients.nunique())
        print('Patient recovery interval',p,low,hi)
        for outcome in ['shared','rival_only','support_only','both_checks','different_checks','low_gain','harm_penalty','all_overlap','total']:
            rows=a if outcome=='total' else a[a.category.ne('shared')] if outcome=='all_overlap' else a[a.category==outcome]
            counts.append(dict(protocol=p,reason=outcome,targets=len(rows),patients=rows.patients.nunique(),
                               initial_empty=int(rows.missed_empty.sum()),overlap_masks=int(rows.overlap_masks.sum()),
                               eligible_masks=int(rows.eligible_masks.sum()),with_strict=int(rows.with_strict.sum()),
                               switches=int(rows.switches.sum())))
    t=pd.DataFrame(counts)
    print(t.to_string(index=False))
    t.to_csv(out/'attrition.csv',index=False)
    print('Validated 6,240 saved choices for 780 protocol-target rows.')
    print('All targets blocked at support had negative unpenalized gain on every overlapping mask.')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['source','trained','out']:parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--selector',type=Path,default=Path(__file__).resolve().parent/'selector')
    run(**vars(parser.parse_args()))

