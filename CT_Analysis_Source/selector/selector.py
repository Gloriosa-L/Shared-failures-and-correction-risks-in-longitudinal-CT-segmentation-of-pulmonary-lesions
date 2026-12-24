"""Train the post-decoding mask selector and its separate review alarm.

The arm order is fixed. Hash-identical foreground sets contribute only once.
The sixth arm is the incumbent and has priority when a mask is duplicated.
No reference information enters make_features or decisions.
"""
import functools
import hashlib
import itertools

import numpy as np
from scipy.special import expit, logit
from sklearn.tree import DecisionTreeRegressor

def N(x):
    """Euclidean norm over the last axis."""
    return np.linalg.norm(x, axis=-1)


def weight(pats):
    """Inverse patient frequency with mean one across eligible observations."""
    names, idx, count = np.unique(pats, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    return w / w.mean()


def make_features(feat, s, seed, arms):
    """Compute per-mask descriptors on a common, axis-aligned native grid.

    First group by target, comparing unique masks and prompt distances.
    A rival is any candidate for a different target in the same patient
    whose baseline centroid is more than 12 mm away. Ignore duplicates
    within each target by retaining the last identical candidate.
    The ordinal of an arm is included only in the relative feature block.
    """
    n = len(feat) // arms
    shape = (n, arms)

    def vec(prefix):
        return feat[[prefix + c for c in 'xyz']].to_numpy(dtype=float).reshape(n, arms, 3)
    q, c, sp, orig = map(vec, ('', 'c', 's', 'o'))
    sz = feat.n.to_numpy(dtype=int).reshape(shape)
    dig = feat.xyz_sha256.to_numpy().reshape(shape)
    assert np.all(sp > 0) and np.all(sz >= 0)
    unit = feat.iloc[::arms].reset_index(drop=True)
    source = np.stack([seed[x] for x in unit.k])
    box = np.zeros(shape)
    vecs = np.zeros((n, arms, 8))
    coord = {}
    vox = {}
    with np.load(s / 'coords.npz', allow_pickle=False) as npz:
        for h in set(dig.ravel()):
            a = npz[h]
            assert a.shape[1] == 3 and hashlib.sha256(a.tobytes()).hexdigest() == h
            assert np.all(a >= 0) and np.all(a < 10000)
            assert a.dtype == np.dtype("<i8") and np.array_equal(np.lexsort(a.T), np.arange(len(a)))
            coord[h] = a.astype(float)
            vox[h] = frozenset(((a[:, 0] * 10000 + a[:, 1]) * 10000 + a[:, 2]).tolist())

    @functools.lru_cache(None)
    def overlap(h, u):
        a, b = (vox[h], vox[u])
        return 2 * len(a & b) / max(1, len(a) + len(b))
    local = np.zeros((n, arms, arms))
    rival = np.zeros(shape)
    dupe = np.zeros(shape, bool)
    for i in range(n):
        seen = set()
        for a in reversed(range(arms)):
            h = dig[i, a]
            dupe[i, a] = h in seen
            seen.add(h)
            points = coord[h]
            assert len(points) == sz[i, a] == len(vox[h])
            if len(points):
                xyz = points * sp[i, a] + orig[i, a]
                mu = xyz.mean(0)
                assert max(abs(mu - c[i, a])) < 0.003
                extent = np.ptp(points, axis=0) + 1
                nl = len(np.unique(points[:, 2]))
                r = xyz - mu
                spectrum = np.maximum(np.linalg.eigvalsh(r.T @ r / len(xyz)), 0)
                vecs[i, a] = [*np.log1p(extent * sp[i, a]), *np.log1p(spectrum), nl / extent[2], len(xyz) / np.prod(extent)]
                peers = [3, 0, 1, 2, 4] if arms == 6 else [0, 1, 2]
                w = next((b for b in peers if b != a and N(q[i, b] - q[i, a]) > 1e-06), a)
                box[i, a] = N(np.maximum(abs(xyz - q[i, w]) - sp[i, a] / 2, 0)).min()
            for b in range(a):
                local[i, a, b] = local[i, b, a] = overlap(h, dig[i, b])
    for _, group in unit.groupby(['tag', 'patient']):
        for i, j in itertools.combinations(group.index, 2):
            if N(source[i] - source[j]) <= 12:
                continue
            for a in range(arms):
                for b in range(arms):
                    d = overlap(dig[i, a], dig[j, b])
                    rival[i, a] = max(rival[i, a], d)
                    rival[j, b] = max(rival[j, b], d)
    ind = (dig[:, :, None] != dig[:, None, :]) & ~dupe[:, None, :] & (sz[:, None, :] > 0)
    valid = ind.sum(2)

    def stats(v):
        return np.stack([np.max(np.where(ind, v, 0), 2), np.where(ind, v, 0).sum(2) / np.maximum(1, valid), np.where(valid, np.min(np.where(ind, v, 1000000000.0), 2), 0)], 2)
    vol = sz * sp.prod(2)
    sh = stats(local)
    gap = stats(N(q[:, :, None] - q[:, None, :]))
    cg = stats(N(c[:, :, None] - c[:, None, :]))
    g = np.concatenate([vecs, sp, np.stack([np.log1p(sz), np.log1p(vol), sz == 0, N(q - c), box, rival, valid, (ind & (local > 0.5)).sum(2)], 2), sh, gap, cg], 2)
    rel = np.stack([local[:, :, -1], N(q - q[:, -1:]), N(c - c[:, -1:]), N(q - q[:, 0:1])], 2)
    f = np.concatenate([g, g - g[:, -1:], rel, np.broadcast_to(np.eye(arms), (n, arms, arms))], axis=-1)
    assert np.isfinite(f).all()
    return dict(abs=g, rel=f, active=~dupe, n=sz, rival=rival, box=box, share=sh[:, :, 0], prior=local[:, :, -1], hashes=dig)


def fit_head(X, Y, pats, mask, head):
    """Fit 50 shallow, cost-reweighted residual trees. Keep a serializable tree trace."""
    ii = np.nonzero(mask)[0]
    A = X[mask]
    y = Y[mask]
    assert len(y) > 0 and np.isfinite(y).all()
    wt = weight(pats[ii])
    pt = np.zeros(len(y))
    if head in ('quality', 'harm', 'fail'):
        pt[:] = np.average(y, weights=wt)
    Z = X.reshape(-1, X.shape[-1])
    pred = np.full(len(Z), pt[0])
    hist = []
    init = pt[0]
    trees = []
    for step in range(50):
        e = y - pt
        flag = (pt > 0.03) & (y < -0.05) if head == 'gain' else (pt > 0.6) & (y < 0.1) if head == 'quality' else (pt < 0.3) & (y > 0.5) if head in ['fail', 'harm'] else (pt > 0.035) & (y <= 0)
        cost = wt * (1 + 1.2 * np.minimum(0.5, abs(e)) + 0.35 * flag)
        tree = DecisionTreeRegressor(max_leaf_nodes=7, min_samples_leaf=24, max_features=0.6, random_state=164000 + step)
        tree.fit(A, e, sample_weight=cost)
        pt += 0.085 * tree.predict(A)
        pred += 0.085 * tree.predict(Z)
        if step in [0, 9, 24, 49]:
            hist.append(dict(head=head, step=step + 1, n=len(y), n_patient=len(set(pats[ii])), train_mse=np.average((pt - y) ** 2, weights=wt)))
        t = tree.tree_
        trees.append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(), feature=t.feature.tolist(), threshold=t.threshold.tolist(), value=t.value[:, 0, 0].tolist()))
    return (pred.reshape(mask.shape), hist, dict(init=float(init), lr=0.085, trees=trees))


def heads(F, meta, training, base):
    """Use distinct training proposals, excluding the incumbent for action heads."""
    n = len(meta)
    M = F['active'].shape[1]
    y = np.full((n, M), np.nan)
    y[base] = training
    delta = y - y[:, -1:]
    pred = {}
    history = []
    models = {}
    for head in ['quality', 'gain', 'harm', 'benefit', 'fail']:
        mask = F['active'] & base[:, None]
        if head in ('gain', 'harm', 'benefit'):
            mask[:, -1] = False
        if head == 'fail':
            mask &= F['n'] > 0
        X = F['abs'] if head in ('quality', 'fail') else F['rel']
        Y = dict(quality=y, gain=delta, harm=(delta < -0.05 - 1e-12) * 1.0, benefit=np.maximum(delta, 0), fail=(y == 0) * 1.0)[head]
        p, hist, model = fit_head(X, Y, meta.patient.to_numpy(), mask, head)
        pred[head] = np.clip(p, 0, 1) if head != 'gain' else np.clip(p, -1, 1)
        history += hist
        models[head] = model
    return (pred, history, models)


def calibrate(raw, nn, cal, truth, pats):
    """Fit a log-odds offset on nonempty calibration masks.
    
    Calibration truth is one for a miss. Empty masks always trigger review.
    """
    cal = cal & (nn > 0)
    s = logit(np.clip(raw, 0.0001, 1 - 0.0001))
    d = 0.0
    idx = np.flatnonzero(cal)
    neg = cal & (truth == 0)
    pos = cal & (truth == 1)
    if pos.any() and neg.any():
        w = weight(pats[idx])
        for _ in range(20):
            p = expit(s[idx] + d)
            d -= float((np.dot(w, p - truth[idx]) + 2 * d) / (np.dot(w, p * (1 - p)) + 2))
    score = expit(s + d)
    threshold = float(np.quantile(score[neg], 0.95, method='higher')) if neg.any() else 0.5
    empty = nn == 0
    return (np.where(empty, 1, score), (score > threshold) | empty, dict(n_cal=len(idx), n_event=int(pos.sum()), n_neg=int(neg.sum()), intercept=d, threshold=threshold, shifted=bool(pos.any() and neg.any())))

