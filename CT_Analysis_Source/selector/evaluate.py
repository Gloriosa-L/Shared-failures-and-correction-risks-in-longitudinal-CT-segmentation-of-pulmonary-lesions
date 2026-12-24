"""Reference-based scoring after predictions have been serialized and sealed."""
from pathlib import Path
import argparse
import itertools
import json
import sys
import os
if not __debug__:
    raise RuntimeError('Do not disable assertions.')
sys.path.insert(0, str(Path(__file__).resolve().parent))
for name in ('OMP', 'OPENBLAS', 'BLIS', 'MKL', 'NUMEXPR'):
    os.environ[name + '_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from train import ARMS, inputs, sha, json_out


def voxels(array):
    """Represent sparse integer XYZ triples by unique integer keys within a scan."""
    a = np.asarray(array)
    assert a.shape[1:] == (3,) and a.dtype.kind in 'iu'
    assert np.all((0 <= a) & (a < 10000))
    key = frozenset(np.ravel_multi_index(a.astype('int64').T, (10000,)*3).tolist())
    assert len(key) == len(a)
    return key


def dice(mask, reference):
    if not reference:
        raise ValueError('The evaluation protocol requires present, annotated targets.')
    return 2 * len(mask & reference) / (len(mask) + len(reference))


def bounds(masks, reference):
    """Two answer-dependent diagnostic bounds. Do not call during fitting or inference."""
    union = frozenset.union(*masks)
    common = frozenset.intersection(*masks)
    supported = union & reference
    # Common false positives cannot be removed by a disagreement-only method.
    fixed = supported | (common - reference)
    return dict(
        distinct=len(set(masks)), distinct_nonempty=len(set(masks) - {frozenset()}),
        any_hit=int(bool(supported)), union_tp=len(supported), common_fp=len(common - reference),
        best_whole=max(dice(a, reference) for a in masks),
        best_disagreement=dice(fixed, reference)
    )


def edit_gain(mask, reference, add, remove):
    """Exact change for an admissible edit, for training diagnostics or scoring only."""
    if (add & mask) or not remove.issubset(mask):
        raise ValueError('Additions must be outside, deletions inside the starting foreground.')
    diff = len(add) - len(remove)
    numerator = 2 * (len(add & reference) - len(remove & reference)) - dice(mask, reference) * diff
    return numerator / (len(mask) + len(reference) + diff)


def exact(p, n):
    return float(binomtest(int(p), int(n+p), 0.5).pvalue) if n+p else 1.0


def holm(p):
    values = np.asarray(p, float)
    order = np.argsort(values)
    result = np.empty_like(values)
    result[order] = np.minimum(1, np.maximum.accumulate(
        values[order] * np.arange(len(values), 0, -1)))
    return result


def paired(delta, weights):
    """Conditional intervals for fixed predictions, one observation per distinct person."""
    y = np.asarray(delta, float)
    mean = y.mean()
    lo, hi = np.quantile(weights @ y, [0.025, 0.975])
    pos, neg = (y > 1e-10).sum(), (y < -1e-10).sum()
    loo = (y.sum() - y)/(len(y) - 1)
    return dict(diff=mean, lo=lo, hi=hi, pos=pos, neg=neg, p=exact(pos,neg),
                loo_min=loo.min(), loo_max=loo.max())


def factorial(mode, scores, weights):
    """Joint tests for three factorial terms, four interactions and the protected switch."""
    contrasts = {'IRH111 vs keep':scores.IRH111 - scores.unchanged}
    for r in range(1, 4):
        for factors in itertools.combinations(range(3), r):
            label = ''.join('IRH'[j] for j in factors)
            value = 0
            for i in range(8):
                code = format(i, '03b')
                sign = np.prod([1 if code[j] == '1' else -1 for j in factors])
                value += sign * scores['IRH'+code]
            contrasts[label] = value / (2 ** (3-r))
    return [dict(mode=mode, contrast=code, **paired(x, weights))
            for code, x in contrasts.items()]


def remeasure(source, trained):
    """Load references only here. Verify both the train inputs and the saved predictions."""
    seal = json.loads((trained/'seal.json').read_bytes())
    for folder, hashes in [(source,seal['inputs']), (trained,seal['outputs'])]:
        for filename, digest in hashes.items():
            assert sha(folder/filename) == digest
    x, _ = inputs(source)
    x = x[x.role == 'test']
    meta = pd.read_csv(source/'subgroups.csv', dtype={'k':str}).set_index('k')
    assert meta.index.is_unique and meta.high.isin([0,1]).all()
    assert set(meta.index) == set(x.k)
    preds = pd.read_csv(trained/'predictions.csv', dtype={'k':str, 'patient':str})
    values = pd.read_csv(trained/'heads.csv', dtype={'k':str})
    assert not preds.duplicated(['method', 'tag', 'k']).any()
    assert set(preds.method) == {'unchanged'} | {f'IRH{i:03b}' for i in range(8)}
    assert len(preds) == 9 * len(meta) * 2
    scores, diagnostics = [], []
    arms = []
    with np.load(source/'coords.npz', allow_pickle=False) as archive:
        coords = {h:voxels(archive[h]) for h in set(x.xyz_sha256)}
    with np.load(source/'reference.npz', allow_pickle=False) as buf:
        y = {key:voxels(buf[key]) for key in buf.files}
    historic = {}
    if (source/'historical.npz').exists():
        with np.load(source/'historical.npz', allow_pickle=False) as buf:
            historic = {key:voxels(buf[key]) for key in buf.files}
    predictions = {k:v for k,v in preds.groupby(['tag','k'])}
    heads_by_key = {k:v.sort_values('arm') for k,v in values.groupby(['tag','k'])}
    for (tag, k), group in x.groupby(['tag','k']):
        p = predictions[tag,k]
        mode = group['mode'].iloc[0]
        patient = group.patient.iloc[0]
        assert len(p) == 9 and p.patient.eq(patient).all() and p['mode'].eq(mode).all()
        base = dict(mode=mode, k=k, patient=patient, group=meta.loc[k,'group'],
                    high=int(meta.loc[k,'high']), ref=len(y[k]))
        if mode == 'cross':
            assert tag[0] == base['group']
        reference = y[k]
        scan = y['scan_'+patient]
        assert reference and reference.issubset(scan)
        proposals = [coords[d] for d in group.xyz_sha256]
        prior = proposals[-1]
        prior_dice = dice(prior, reference)
        b = bounds(proposals,reference)
        hdr = heads_by_key[tag,k]
        assert np.array_equal(hdr.arm.values, np.arange(ARMS))
        admissible = hdr.active & (hdr.rival <= max(0.5, hdr.rival.iloc[-1])) & (hdr.share > 0)
        if prior:
            admissible &= ((hdr.prior > 0) | (hdr.share > 0.5))
        utility = hdr.gain - 0.5*hdr.harm
        hits = np.array([bool(q & reference) for q in proposals])
        for a, q in enumerate(proposals):
            arms.append(dict(**base,arm=a,n=len(q),tp=len(q&reference),dice=dice(q,reference)))
        diag = dict(**base, **b, base_miss=int(prior_dice == 0),
                    good_supported=int((hits & admissible).any()),
                    positive=int((hits & admissible & (utility > 0.03)).any()))
        candidates = [(r.method, proposals[r.pick], r.pick != ARMS-1, r.alarm, r.risk)
                      for r in p.itertuples()]
        if historic:
            q = historic[mode+'_'+k]
            candidates.append(('historical',q,q!=prior,None,None))
            diag['historical_miss'] = int(not (q & reference))
        diagnostics.append(diag)
        for method, q, changed, alarm, risk in candidates:
            s = dice(q, reference)
            tp = len(q & reference)
            rival_tp = len((q & scan) - reference)
            hit = tp > 0
            rescue = not prior_dice and hit
            loss = s < prior_dice - 0.05 - 1e-12
            scores.append(dict(**base, method=method, change=int(changed), dice=s, n=len(q),
                               tp=tp, other=rival_tp, empty=int(not q), zero=int(not hit),
                               nonempty_zero=int(not hit and bool(q)),
                               rescue=int(rescue), newzero=int(prior_dice > 0 and not hit),
                               overlap_recall_precision50=int(rescue and rival_tp==0 and
                                                              2*tp >= max(len(q),len(reference))),
                               harm=int(base['high'] and loss), any_large_loss=int(loss),
                               current_high_loss=int(prior_dice>=0.8 and loss),
                               bad_fill=int(not prior and bool(q) and not hit),
                               fn=int(bool(q) and not hit and not alarm) if alarm is not None else None,
                               fp=int(hit and alarm) if alarm is not None else None,
                               sq_error=(risk-int(not hit))**2 if q and risk is not None else None))
    return pd.DataFrame(scores),pd.DataFrame(diagnostics),pd.DataFrame(arms)


def summarize(scores, diagnostics, arms):
    summary, coverage, effects, paired_rows, arm_rows = [], [], [], [], []
    for mode, block in scores.groupby('mode'):
        n = block.patient.nunique()
        weights = np.random.default_rng(204).multinomial(n, np.full(n,1/n), size=20000)/n
        patient = block.groupby(['patient','method']).dice.mean().unstack()
        miss = block.groupby(['patient','method']).zero.max().unstack()
        effects.extend(factorial(mode,patient,weights))
        for method, g in block.groupby('method'):
            assert len(g) == g.k.nunique() and g.patient.nunique() == n
            small = g.ref.between(10,49)
            tiny = g.ref < 10
            counts = g[['change','empty','zero','nonempty_zero','rescue','newzero','harm',
                        'current_high_loss','any_large_loss','overlap_recall_precision50',
                        'bad_fill','fn','fp']].sum(min_count=1).to_dict()
            if method == 'historical':
                for key in ['change','rescue','newzero','harm','current_high_loss',
                            'any_large_loss','overlap_recall_precision50','bad_fill']:
                    counts[key] = None
            summary.append(dict(mode=mode,method=method,targets=len(g),patients=n,
                                small_n=small.sum(),tiny_n=tiny.sum(),fixed_n=g.high.sum(),
                                mean=g.dice.mean(),patient=patient[method].mean(),
                                small=g.loc[small,'dice'].mean(),tiny=g.loc[tiny,'dice'].mean(),
                                **counts,risk_brier=g.sq_error.mean()))
        for other in [s for s in ['unchanged','historical'] if s in patient.columns]:
            for target in patient.columns:
                if target == other:
                    continue
                flags = miss[target] - miss[other]
                paired_rows.append(dict(mode=mode,method=target,reference=other,
                                        mcnemar=exact((flags<0).sum(),(flags>0).sum()),
                                        **paired(patient[target]-patient[other],weights)))
        d = diagnostics[diagnostics['mode'] == mode]
        initial = d[d.base_miss == 1]
        coverage.append(dict(mode=mode,targets=len(d),distinct=d.distinct.mean(),
                             distinct_nonempty=d.distinct_nonempty.mean(),initial_misses=len(initial),
                             shared_misses=(1-initial.any_hit).sum(),
                             no_supported_hit=(initial.any_hit-initial.good_supported).sum(),
                             utility_blocked=(initial.good_supported-initial.positive).sum(),
                             admissible_hit=initial.positive.sum(),
                             best_whole=d.best_whole.mean(),best_disagreement=d.best_disagreement.mean(),
                             historical_shared_misses=((1-d.any_hit)*d.historical_miss).sum()
                             if 'historical_miss' in d else None))
        for arm, g in arms[arms['mode'] == mode].groupby('arm'):
            arm_rows.append(dict(mode=mode,arm=arm,targets=len(g),mean=g.dice.mean(),
                                 small=g.loc[g.ref.between(10,49),'dice'].mean(),
                                 patient=g.groupby('patient').dice.mean().mean(),
                                 empty=(g.n==0).sum(),zero=(g.tp==0).sum()))
    effects = pd.DataFrame(effects)
    effects['holm'] = holm(effects.p)
    return {'metrics':pd.DataFrame(summary),'coverage':pd.DataFrame(coverage),
            'paired':pd.DataFrame(paired_rows),'factorial':effects,'arms':pd.DataFrame(arm_rows)}


def evaluate(source, trained, out):
    scores, diag, arms = remeasure(source, trained)
    output = summarize(scores, diag, arms)
    out.mkdir(parents=True,exist_ok=False)
    for name, df in output.items():
        df.to_csv(out/(name+'.csv'), index=False, lineterminator='\n')
    json_out(out/'checksums.json',{f.name:sha(f) for f in out.glob('*.csv')})
    print(output['coverage'].to_string(index=False))
    print(output['metrics'].query("method in ('IRH111','unchanged','historical')").to_string(index=False))
    return output


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('input','trained','output'):
        ap.add_argument(arg, type=Path)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.input,args.trained,args.output)
