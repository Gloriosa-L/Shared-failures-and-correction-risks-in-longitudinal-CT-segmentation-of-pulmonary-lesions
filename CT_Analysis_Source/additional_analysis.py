"""Additional descriptive analyses of six fixed masks. Requires separately prepared inputs.
Run with --source LOCAL_INPUT --trained FINAL_FIT --out NEW_DIRECTORY.
The two training-free controls receive masks only. Reference scoring follows selection.
"""
from pathlib import Path
import sys, argparse
sys.path.insert(0,str(Path(__file__).resolve().parent/'selector'))
from evaluate import inputs, voxels, remeasure, dice, np, pd
from collections import Counter

def controls(masks):
    assert len(masks)==6
    votes=Counter(v for m in masks for v in m)
    majority=frozenset(v for v,count in votes.items() if count>=4)
    pool=list(dict.fromkeys([masks[-1],*masks[:-1]]))
    pool=[m for m in pool if m]
    medoid=max(pool,key=lambda m:sum(dice(m,o) for o in pool)) if pool else frozenset()
    return dict(keep=masks[-1],vote=majority,medoid=medoid)

def main(source,trained,out):
    x,_=inputs(source)
    x=x[x.role=='test']
    with np.load(source/'coords.npz',allow_pickle=False) as archive:
        coords={h:voxels(archive[h]) for h in set(x.xyz_sha256)}
    selected={}
    for (mode,k),g in x.groupby(['mode','k']):
        ordered=g.sort_values('arm')
        assert ordered.arm.tolist()==list(range(6))
        selected[mode,k]=controls([coords[d] for d in ordered.xyz_sha256])
    scores,diag,arms=remeasure(source,trained)
    with np.load(source/'reference.npz',allow_pickle=False) as archive:
        refs={k:voxels(archive[k]) for k in x.k.unique()}
    out.mkdir(exist_ok=False,parents=True)
    s4,s5=[],[]
    for mode in ['five','cross']:
        z=diag[diag['mode']==mode].sort_values(['patient','k']).reset_index(drop=True)
        idx=sorted(z.patient.unique())
        assert len(z)==390 and len(idx)==71 and len(z.k.unique())==390
        w=np.random.default_rng(204).multinomial(len(idx),np.full(len(idx),1/len(idx)),size=20000).astype(float)
        def bypatient(a,func='sum'):
            return pd.Series(np.asarray(a),index=z.patient).groupby(level=0).agg(func).reindex(idx).to_numpy()
        def proportion(label,a,b):
            aa=bypatient(a)
            bb=bypatient(b)
            assert (aa<=bb).all()
            nom,den=w@aa,w@bb
            keep=den>0
            low,high=np.quantile(nom[keep]/den[keep],[.025,.975])
            s4.append(dict(protocol=mode,outcome=label,numerator=aa.sum(),denominator=bb.sum(),
               proportion=aa.sum()/bb.sum(),low=low,high=high,patients_affected=(aa>0).sum(),
               patients_eligible=(bb>0).sum(),draws_used=keep.sum()))
        initial=z.base_miss.eq(1)
        allrows=np.ones(len(z),int)
        common=initial & z.any_hit.eq(0)
        proportion('Initial miss / all',initial,allrows)
        proportion('Shared miss / all',common,allrows)
        proportion('Shared miss / initial misses',common,initial)
        proportion('Any overlap available / initial misses',initial & ~common,initial)
        results={name:[selected[mode,k][name] for k in z.k] for name in ['keep','vote','medoid']}
        prior=results['keep']
        gt=[refs[k] for k in z.k]
        orig=np.array([dice(m,g) for m,g in zip(prior,gt)])
        for name in ['keep','vote','medoid','IRH000','IRH111']:
            if name.startswith('IRH'):
                data=scores[(scores['mode']==mode)&(scores.method==name)].set_index('k').loc[z.k]
                v=data.dice.to_numpy()
                empty=int(data['empty'].sum())
                edits=data.change.sum()
            else:
                masks=results[name]
                v=np.array([dice(m,g) for m,g in zip(masks,gt)])
                edits=sum(m!=p for m,p in zip(masks,prior))
                empty=sum(not m for m in masks)
            miss=v==0
            loss=v<orig-.05-1e-12
            per=bypatient(v,'mean')
            delta=bypatient(v-orig,'mean')
            low,high=np.quantile(w@delta/len(idx),[.025,.975])
            s5.append(dict(protocol=mode,method=name,changes=edits,target_dice=v.mean(),patient_dice=per.mean(),
               difference=delta.mean(),low=low,high=high,empty=empty,misses=miss.sum(),
               recovered=((orig==0)&~miss).sum(),new_misses=((orig>0)&miss).sum(),loss_all=loss.sum(),
               loss_270=(loss & z.high.eq(1)).sum(),loss_current=(loss & (orig>=.8)).sum(),current_n=(orig>=.8).sum()))
            if name=='IRH111':
                assert np.array_equal(miss,initial)
                proportion('Guarded loss / all',loss,allrows)
                proportion('Guarded loss / current high',loss & (orig>=.8),orig>=.8)
    for name,rows in [('S4',s4),('S5',s5)]:
        df=pd.DataFrame(rows)
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.15g')
        print(df.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','trained','out']:
        p.add_argument('--'+k,required=True,type=Path)
    main(**vars(p.parse_args()))

