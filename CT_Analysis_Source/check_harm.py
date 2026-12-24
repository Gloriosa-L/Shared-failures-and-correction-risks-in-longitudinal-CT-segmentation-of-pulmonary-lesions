"""Verify the three additional aggregate files without patient data."""
from pathlib import Path
import argparse
import math
import csv
from scipy.stats import binomtest


def same(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)


def check(folder, expected):
    def read(p):
        with p.open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))
    am=read(folder/'harm_ablation.csv')
    lm=read(folder/'harm_losses.csv')
    pm=read(folder/'harm_intervals.csv')
    assert len(am)==16 and len(pm)==24
    metrics={(r['mode'],r['method']):r for r in read(expected/'metrics.csv')}
    cov={r['mode']:r for r in read(expected/'coverage.csv')}
    for r in am:
        m=metrics[r['protocol'],r['method']]
        for a,b in [('switched','change'),('recovered','rescue'),('strict','overlap_recall_precision50'),
                    ('new_misses','newzero'),('loss_all','any_large_loss'),('loss_270','harm'),('loss_current','current_high_loss')]:
            same(r[a],m[b])
        same(r['initial_misses'],cov[r['protocol']]['initial_misses'])
        assert int(r['loss_in_people'])<=int(r['loss_all'])
    for r in pm:
        for a,b,c,d,e in [('targets_with_event','targets_eligible','rate','cp_low','cp_high'),
                          ('patients_with_event','patients_eligible','patient_any_rate','patient_cp_low','patient_cp_high')]:
            k,n=int(r[a]),int(r[b])
            same(k/n,r[c])
            low,high=binomtest(k,n).proportion_ci(.95,method='exact')
            same(low,r[d]); same(high,r[e])
        if float(r['rate']) in [0,1]:
            assert r['cluster_low']==r['cluster_high']=='NA'
        else:
            assert float(r['cluster_low'])<=float(r['cluster_high'])
        assert 0<int(r['valid_draws'])<=20000
    for mode in ['five','cross']:
        ls=[r for r in lm if r['protocol']==mode]
        m=metrics[mode,'IRH111']
        same(len(ls),m['any_large_loss'])
        same(sum(int(r['historical_high']) for r in ls),m['harm'])
        same(sum(int(r['current_high']) for r in ls),m['current_high_loss'])
        for r in ls:
            same(float(r['final_dice'])-float(r['initial_dice']),r['change'])
            assert float(r['change'])<-.05
            assert int(r['current_high'])==int(float(r['initial_dice'])>=.8)
        for r in pm:
            if r['protocol']==mode:
                field={'Switch / all':'change','Large loss / all':'any_large_loss','Recovery / initial misses':'rescue',
                       'Strict recovery / initial misses':'overlap_recall_precision50'}.get(r['outcome'])
                if field:same(r['targets_with_event'],m[field])
    print('Verified 16 ablations, 24 descriptive proportions and',len(lm),'loss records.')


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=root/'sensitivity')
    p.add_argument('--expected',type=Path,default=root/'selector/expected')
    check(**vars(p.parse_args()))

