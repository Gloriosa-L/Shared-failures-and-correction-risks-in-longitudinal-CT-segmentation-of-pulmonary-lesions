"""Recalculate the paired simultaneous intervals in Table S7 from sealed predictions.
The reference 3C masks are necessary for the upstream and total contrasts.
"""
from pathlib import Path
import argparse, sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'selector'))
from evaluate import remeasure, np, pd

def calculate(scores):
    t=scores.groupby(['patient','group','mode','method']).dice.mean().unstack('method')
    c=pd.DataFrame(dict(upstream=t.unchanged-t.historical,edit=t.IRH111-t.unchanged,total=t.IRH111-t.historical))
    five=c.xs('five',level='mode')
    cross=c.xs('cross',level='mode')
    a=cross.xs('A',level='group',drop_level=False).sort_index()
    b=cross.xs('B',level='group',drop_level=False).sort_index()
    assert len(a)==39 and len(b)==32
    order=a.index.append(b.index)
    views={'five':five,'cross':cross,'AtoB':b,'BtoA':a}
    matrix=np.column_stack([s.reindex(order,fill_value=0).values/len(s) for s in views.values()])
    point=matrix.sum(axis=0)
    rng=np.random.default_rng(204037)
    boot=np.vstack([np.column_stack([rng.multinomial(n,[1/n]*n,size=1000) for n in (39,32)])@matrix for _ in range(20)])
    sd=boot.std(axis=0,ddof=1)
    critical=np.quantile(np.max(np.abs((boot-point)/sd),axis=1),0.95)
    rows=[]
    for name,s in views.items():
        s=s.sort_index()
        n=len(s)
        draws=np.random.default_rng(204).multinomial(n,[1/n]*n,size=20000)
        marg=draws@s.values/n
        for col,v in enumerate(s.columns):
            j=len(rows)
            rows.append([name,v,point[j],*np.quantile(marg[:,col],[.025,.975]),
                         *np.quantile(boot[:,j],[.025,.975]),sd[j],critical,
                         point[j]-critical*sd[j],point[j]+critical*sd[j]])
    return pd.DataFrame(rows,columns='scope contrast patient_delta raw_lo raw_hi strat_lo strat_hi sd critical joint_lo joint_hi'.split())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','trained','out']:
        p.add_argument('--'+k,required=True,type=Path)
    args=p.parse_args()
    scores,*_=remeasure(args.source,args.trained)
    def labels(method):
        d=scores[scores.method==method].set_index(['mode','k']).sort_index()
        return d[['zero','empty']]
    assert labels('unchanged').equals(labels('IRH111'))
    df=calculate(scores)
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'S7.csv').open('x',encoding='utf8',newline='') as f:df.to_csv(f,index=False,float_format='%.15g')
    print(df[['scope','contrast','joint_lo','joint_hi']].to_string(index=False))

