"""Train from six decoded masks per target. No evaluation masks are opened."""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

if not __debug__:
    raise RuntimeError('Use a normal Python interpreter, without -O.')
sys.path.insert(0, str(Path(__file__).resolve().parent))
for name in ('OMP', 'OPENBLAS', 'BLIS', 'MKL', 'NUMEXPR'):
    os.environ[name + '_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from selector import make_features, heads, calibrate

FEATURES = 'tag patient k arm n xyz_sha256 ox oy oz sx sy sz x y z cx cy cz'.split()
FOLDS = '01234AB'
ARMS = 6


def sha(p):
    with open(p, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_out(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n',
                    encoding='utf-8')


def decisions(features, scores):
    """Enumerate the full 2^3 action-level factorial, holding the fitted scores fixed."""
    n = features['n']
    incumbent = np.full(n.shape[0], ARMS - 1)
    result = {'unchanged': incumbent}
    live = features['active'] & (n > 0)
    safe = features['rival'] <= np.maximum(0.5, features['rival'][:, -1:])
    support = (features['share'] > 0) & (
        (features['prior'] > 0) | (n[:, -1:] == 0) | (features['share'] > 0.5)
    )
    for i, r, h in itertools.product((0, 1), repeat=3):
        keep = live.copy()
        if i:
            keep &= safe
        if r:
            keep &= support
        keep[:, -1] = False
        utility = np.where(keep, scores['gain'] - 0.5 * h * scores['harm'], -np.inf)
        result[f'IRH{i}{r}{h}'] = np.where(
            utility.max(axis=1) > 0.03, utility.argmax(axis=1), incumbent
        )
    return result


def inputs(source):
    x = pd.read_csv(source / 'prompts.csv', dtype={'k': str, 'patient': str})
    assert set(x) == set(FEATURES + ['role'])
    assert x.notna().all().all()
    assert x['tag'].str.fullmatch('[0-4AB]_(?:-1|0|1|2)').all()
    x['fold'] = x.tag.str.split('_').str[0]
    x['mode'] = np.where(x.fold.isin(('A', 'B')), 'cross', 'five')
    x = x.sort_values(['fold', 'k', 'arm']).reset_index(drop=True)
    assert not x.duplicated(['fold', 'k', 'arm']).any()
    assert x.groupby('k').patient.nunique().eq(1).all()
    assert x.groupby(['fold', 'patient']).role.nunique().eq(1).all()
    assert x.groupby(['fold', 'patient']).tag.nunique().eq(1).all()
    assert x.groupby(['fold', 'k']).size().eq(ARMS).all()
    assert (x.arm.to_numpy().reshape(-1, ARMS) == np.arange(ARMS)).all()
    assert set(x.fold) == set(FOLDS)
    assert (x.role.eq('train_oof') == ~x.tag.str.endswith('_-1')).all()
    assert set(x.role) == {'cal', 'test', 'train_oof'}
    assert x.groupby('k').fold.nunique().eq(len(FOLDS)).all()
    assert x.groupby(['mode', 'k']).role.apply(lambda a: (a == 'test').sum()).eq(ARMS).all()
    seed = pd.read_csv(source / 'baseline.csv', dtype={'k':str}).set_index('k')
    assert seed.index.is_unique
    assert set(seed.columns) == {'bx', 'by', 'bz'} and set(seed.index) == set(x.k)
    assert np.isfinite(seed.to_numpy()).all()
    return x, {key: row.to_numpy() for key, row in seed[['bx','by','bz']].iterrows()}


def labels(source, fold, role, meta):
    """Read only outcomes for this training or calibration subset."""
    assert role in ('train_oof', 'cal')
    z = pd.read_csv(source / f'{fold}_{role}.csv', dtype={'k':str})
    assert set(z.columns) == {'k', 'arm', 'dice'}
    idx = pd.MultiIndex.from_product([meta.loc[meta.role == role, 'k'], range(ARMS)])
    v = z.set_index(['k', 'arm']).dice
    assert v.index.is_unique
    assert len(v) == len(idx) and v.between(0, 1).all()
    return v.loc[idx].to_numpy().reshape(-1, ARMS)


def train(source, out):
    out.mkdir(parents=True, exist_ok=False)
    x, seed = inputs(source)
    files = ['prompts.csv', 'baseline.csv', 'coords.npz']
    files += [f'{k}_{r}.csv' for k in FOLDS for r in ['cal', 'train_oof']]
    hashes = {f:sha(source / f) for f in files}
    meta = x.iloc[::ARMS].reset_index(drop=True)
    all_features = make_features(x[FEATURES], source, seed, ARMS)
    all_heads, history, pred, calibration = [], [], [], []
    for fold in FOLDS:
        mask = meta.fold.eq(fold).to_numpy()
        m = meta.loc[mask].reset_index(drop=True)
        f = {name: values[mask] for name, values in all_features.items()}
        tr, ca, te = [m.role.eq(r).to_numpy() for r in ('train_oof', 'cal', 'test')]
        assert min(tr.sum(), ca.sum(), te.sum()) > 0
        training = labels(source, fold, 'train_oof', m)
        h, hist, model = heads(f, m, training, tr)
        history.extend(dict(fold=fold, **d) for d in hist)
        json_out(out / f'model_{fold}.json', model)
        sample = m.loc[ca | te, ['tag', 'k', 'patient', 'role']].copy()
        recorded = sample.loc[sample.index.repeat(ARMS)].reset_index(drop=True)
        recorded['arm'] = np.tile(np.arange(ARMS), len(sample))
        for key, value in dict(active=f['active'], share=f['share'], prior=f['prior'],
                               rival=f['rival'], **h).items():
            recorded[key] = value[ca | te].ravel()
        all_heads.append(recorded)
        policies = decisions(f, h)
        # The alarm only emits review flags after the choice has been made.
        miss = np.full((len(m), ARMS), np.nan)
        miss[ca] = labels(source, fold, 'cal', m) == 0
        for method, pick in policies.items():
            sel = np.arange(len(m)), pick
            risks, flags, settings = calibrate(
                h['fail'][sel], f['n'][sel], ca, miss[sel], m.patient.to_numpy()
            )
            calibration.append(dict(fold=fold, method=method, **settings))
            rows = m.loc[te, ['mode','tag','k','patient']].copy()
            rows['method'] = method
            rows['pick'] = pick[te]
            rows['risk'] = risks[te]
            rows['alarm'] = flags[te]
            pred.append(rows)
        print(f'Fold {fold}: {tr.sum()} train, {ca.sum()} calibration, {te.sum()} test', flush=True)
    for name, values in [('predictions',pd.concat(pred)), ('heads',pd.concat(all_heads)),
                         ('training',pd.DataFrame(history)), ('calibration',pd.DataFrame(calibration))]:
        values.to_csv(out / (name + '.csv'), index=False, lineterminator='\n')
    assert hashes == {f:sha(source / f) for f in files}
    json_out(out / 'seal.json', {'inputs':hashes, 'outputs':{p.name:sha(p) for p in out.iterdir()}})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', type=Path)
    ap.add_argument('output', type=Path, help='A new output folder')
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        train(args.input, args.output)
