"""Check aggregate arithmetic or compare a local full-study rerun to the reference tables."""
from pathlib import Path
import argparse
import hashlib
import sys
import pandas as pd
import numpy as np

if not __debug__:
    raise RuntimeError('Do not disable assertions.')
base = Path(__file__).resolve().parent
sys.path.insert(0,str(base))
from evaluate import exact,holm


def check(folder):
    def table(name):
        return pd.read_csv(folder/(name+'.csv'))
    m,c,e,a,p = map(table,['metrics','coverage','factorial','arms','paired'])
    assert m.targets.eq(390).all() and m.patients.eq(71).all()
    assert m.small_n.eq(172).all() and m.tiny_n.eq(21).all() and m.fixed_n.eq(270).all()
    assert m.zero.eq(m['empty']+m.nonempty_zero).all()
    assert set(m['mode'])=={'five','cross'}
    assert len(e)==16 and len(a)==12 and len(c)==2 and len(m)==20
    np.testing.assert_allclose(e.holm,holm(e.p))
    np.testing.assert_allclose(e.p,[exact(v.pos,v.neg) for v in e.itertuples()])
    for mode in ['five','cross']:
        g=m[m['mode']==mode].set_index('method')
        arms = a[a['mode']==mode]
        base_arm = arms[arms.arm==5].iloc[0]
        keep,protected=g.loc['unchanged'],g.loc['IRH111']
        for column in ['mean','empty','zero','patient','small']:
            assert abs(keep[column]-base_arm[column]) < 1e-12
        dg=c[c['mode']==mode].iloc[0]
        assert keep.zero==dg.initial_misses
        assert dg.initial_misses==dg.shared_misses+dg.no_supported_hit+dg.utility_blocked+dg.admissible_hit
        assert dg.best_disagreement >= dg.best_whole >= arms['mean'].max()
        assert (g.drop('historical').zero == keep.zero-g.drop('historical').rescue+g.drop('historical').newzero).all()
        for row in p[p['mode']==mode].itertuples():
            assert abs(g.loc[row.method,'patient']-g.loc[row.reference,'patient']-row.diff)<1e-12
        for row in e[e['mode']==mode].itertuples():
            if row.contrast == 'IRH111 vs keep':
                est = protected.patient - keep.patient
                print(f'{mode}    switched {int(protected.change)}    rescued {int(protected.rescue)}'
                      f'    mean within-patient difference {est:+.6f} [{row.lo:+.6f}, {row.hi:+.6f}]')
            else:
                factors = ['IRH'.index(s) for s in row.contrast]
                est=sum(np.prod([1 if code[3+j]=='1' else -1 for j in factors])*v.patient
                        for code,v in g.iterrows() if code.startswith('IRH')) / (2**(3-len(factors)))
            assert abs(est-row.diff)<1e-12


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('local_rerun',nargs='?',type=Path)
    args=ap.parse_args()
    for line in (base/'SHA256SUMS').read_text().splitlines():
        sig,rel=line.split('  ',1)
        assert hashlib.sha256((base/rel).read_bytes()).hexdigest()==sig, rel
    check(base/'expected')
    print('File integrity and aggregate consistency checks passed.')
    if args.local_rerun is not None:
        expected=base/'expected'
        for fn in expected.glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(fn), pd.read_csv(args.local_rerun/fn.name),
                                           check_dtype=False, rtol=0, atol=1e-10)
        print('The five aggregate tables match the full-study reference.')
