"""Post hoc paired-agreement review and proposal diagnostics for Table S6.
Usage mirrors additional_analysis.py. This script never fits a decision rule.
"""
from pathlib import Path
from itertools import combinations
import sys, argparse
sys.path.insert(0,str(Path(__file__).resolve().parent/'selector'))
from evaluate import inputs, voxels, remeasure, dice, np, pd

def agreement(masks):
    s=[dice(m,n) if n else 0.0 for m,n in combinations(masks,2) if m or n]
    return round(float(np.mean(s)),12) if s else None

def main(source,trained,out):
    x,_=inputs(source)
    x=x[x.role=='test']
    with np.load(source/'coords.npz',allow_pickle=False) as archive:
        coords={h:voxels(archive[h]) for h in set(x.xyz_sha256)}
    proposed={}
    for (mode,k),g in x.groupby(['mode','k']):
        masks=[coords[d] for d in g.sort_values('arm').xyz_sha256]
        if masks[-1]:
            proposed[mode,k]=[agreement(masks),agreement(list(dict.fromkeys(masks)))]
    scores,diag,arms=remeasure(source,trained)
    chosen=scores[scores.method=='IRH111'].set_index(['mode','k'])
    with np.load(source/'reference.npz',allow_pickle=False) as archive:
        truth={k:voxels(archive[k]) for k in archive.files}
    records=[]
    for mode in ['five','cross']:
        d=diag[diag['mode']==mode]
        cases=d[d.base_miss==1]
        available=cases[cases.any_hit==1]
        qualified=0
        for row in available.itertuples():
            gt=truth[row.k]
            other=truth['scan_'+row.patient]-gt
            group=x[(x['mode']==mode)&(x.k==row.k)]
            masks=[coords[h] for h in group.xyz_sha256]
            qualified+=int(any(2*len(m & gt)>=max(len(gt),len(m)) and not m&other for m in masks))
        c=chosen.loc[mode]
        v=c[c['empty']==0]
        budget=int(v.fp.sum()+(v.zero-v.fn).sum())
        assert len(v)==len([i for i in proposed if i[0]==mode])
        assert all((mode,k) in proposed for k in v.index)
        for j,method in enumerate(['All masks','Distinct masks','Guarded alarm']):
            r=dict(protocol=mode,method=method,initial_misses=len(cases),overlap_available=len(available),
                qualifying_available=qualified,eligible_overlap=int(available.good_supported.sum()),
                above_threshold=int(available.positive.sum()),nonempty=len(v),events=int(v.zero.sum()),budget=budget)
            if j==2:
                detected=int(v.zero.sum()-v.fn.sum())
                records.append(dict(**r,unranked=0,unranked_misses=0,boundary_ties=0,detected_min=detected,detected_max=detected))
            else:
                rank=pd.Series({k:proposed[mode,k][j] for k in v.index},dtype=float)
                assert rank.notna().sum()>=budget
                t=rank.nsmallest(budget).max()
                n=budget-int((rank<t).sum())
                ties=v.loc[rank==t]
                h=int(v.loc[rank<t].zero.sum())
                records.append(dict(**r,unranked=int(rank.isna().sum()),unranked_misses=int(v.loc[rank.isna()].zero.sum()),
                    boundary_ties=len(ties),detected_min=h+max(0,n-len(ties)+int(ties.zero.sum())),
                    detected_max=h+min(n,int(ties.zero.sum()))))
    out.mkdir(exist_ok=True,parents=True)
    frame=pd.DataFrame(records)
    with (out/'S6.csv').open('x',encoding='utf8',newline='') as f: frame.to_csv(f,index=False)
    print(frame.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','trained','out']:
        p.add_argument('--'+k,required=True,type=Path)
    main(**vars(p.parse_args()))

