"""Fixed-output sensitivity to three patients associated with earlier triggered cases.

Accepts already-scored archives, not CT scans. The historical role file defines the
omission before outcome analysis. Excluding patients from the evaluation set does
not undo any earlier development exposure and does not simulate refitting.
No clinical records or subject keys are written. File names are relative to the
two archive roots. See the accompanying input contract for details.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def analysis(archive, fit, out):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    files = {}

    def data(base, rel, expected=None):
        path = base / rel
        actual = digest(path)
        if expected is not None:
            assert expected == actual, rel
        files[rel] = actual
        return pd.read_csv(path, dtype={'patient': str, 'k': str, 'fold': str})

    receipt = json.loads((archive/'final_stats/receipt.json').read_bytes())
    roles_hash = json.loads((archive/'H_replay/prepared.json').read_bytes())['roles']['roles.csv']
    roles = data(archive, 'H_replay/roles.csv', roles_hash)
    assert not roles.duplicated(['fold','k']).any()
    assert roles.groupby('k').size().eq(7).all()
    assert roles.groupby(['patient','fold']).role.nunique().eq(1).all()
    assert roles.groupby('patient').historical_patient.nunique().eq(1).all()
    assert roles.groupby('k').trigger_target.nunique().eq(1).all()
    flag = roles.historical_patient.eq(1)
    excluded = frozenset(roles.loc[flag, 'patient'])
    assert len(excluded)==3 and roles.patient.nunique()==71
    assert excluded == frozenset(roles.loc[roles.trigger_target.eq(1), 'patient'])
    assert roles.loc[flag,'k'].nunique()==43
    assert roles.loc[roles.trigger_target.eq(1),'k'].nunique()==4
    assert set(roles.loc[flag,'role'])=={'excluded','test'}
    assert roles.loc[flag & roles.role.eq('test')].groupby('k').size().eq(2).all()
    assert len(roles.loc[flag & roles.role.eq('test')])==86
    assert not (roles.role.eq('excluded') & ~flag).any()
    comparison = data(archive,'X_check/roles.csv')
    keys=['fold','patient','k']
    c=roles.merge(comparison, on=keys, how='outer',validate='1:1')
    assert c.role_x.eq(c.role_y).all() and c.historical_patient.eq(c.historical).all()

    seal=json.loads((fit/'final_fit/seal.json').read_bytes())
    p=data(fit, 'local_input/prompts.csv',seal['inputs']['prompts.csv'])
    p['fold']=p.tag.str.split('_').str[0]
    assert p.groupby(keys).size().eq(6).all() and p.groupby(keys).role.nunique().eq(1).all()
    p=p[p.arm.eq(5)][keys+['role']]
    linkage=p.merge(c[keys+['initial','historical']],on=keys,how='outer',validate='1:1')
    assert linkage.initial.eq(linkage.role).all()
    former = linkage[linkage.historical.eq(1)]
    assert len(former)==43*7
    assert former.role.eq('test').sum()==86 and former.role.eq('cal').sum()==7
    assert former.role.eq('train_oof').sum()==208

    joined=data(archive,'final_stats/joined.csv',receipt['outputs']['joined.csv'])
    control=data(archive,'final_stats/tables.csv',receipt['outputs']['tables.csv'])
    spec={'3C':'3C','six-arm5':'Sixth mask','six-protected':'IRH111',
          'H-net-guarded':'Net benefit','K-approved':'Budgeted edits'}
    z=joined[joined.method.isin(spec)].copy()
    mkeys=['mode','k','patient']
    assert not z.duplicated(mkeys+['method']).any()
    assert z.groupby(mkeys).size().eq(len(spec)).all()
    assert z.groupby('k').patient.nunique().eq(1).all()
    assert z.groupby('k').high.nunique().eq(1).all()
    assert set(z['mode'])=={'five','cross'}
    assert z.harm.eq(z.high.eq(1)&(z.gain<-.05-1e-12)).all()
    np.testing.assert_allclose(z.dice-z.base,z.gain,atol=1e-12)
    expected=roles.loc[roles.role.eq('test'),keys].copy()
    expected['mode']=np.where(expected.fold.str.isdigit(),'five','cross')
    pred=data(fit,'final_fit/predictions.csv',seal['outputs']['predictions.csv'])
    pred=pred[pred.method.eq('IRH111')].copy()
    pred['fold']=pred.tag.str.split('_').str[0]
    l=pred.merge(expected,on=mkeys+['fold'],how='outer',validate='1:1')
    assert l.pick.notna().all() and len(l)==780
    chk=l.merge(z[z.method.eq('six-protected')],on=mkeys,how='outer',validate='1:1')
    assert chk.pick.ne(5).eq(chk.changed).all()
    assert len(chk)==780
    ix=z[z.method=='six-protected'].set_index(mkeys).sort_index()
    keep=z[z.method=='six-arm5'].set_index(mkeys).sort_index()
    np.testing.assert_allclose(ix.base,keep.dice,atol=1e-12)
    np.testing.assert_allclose(z[z.method=='H-net-guarded'].set_index(mkeys).sort_index().base,
                               z[z.method=='K-approved'].set_index(mkeys).sort_index().base,atol=1e-12)
    targets=data(archive,'impact204/targets.csv')
    sample=targets.set_index(mkeys).sort_index()
    assert sample.index.equals(ix.index)
    np.testing.assert_allclose(sample.protected,ix.dice,atol=1e-12)
    np.testing.assert_allclose(sample.input5,ix.base,atol=1e-12)
    assert sample.pick.eq(l.set_index(mkeys).sort_index().pick).all()
    masks=data(fit,'local_input/subgroups.csv').set_index('k')
    assert masks.high.reindex(z.k).to_numpy().tolist()==z.high.to_numpy().tolist()
    for rel in ('H_replay/targets.csv','K/assess/targets.csv'):
        expected_hash=receipt['inputs'][rel.replace('/','\\')]
        raw=data(archive,rel,expected_hash)
        if rel.startswith('H'):
            take=raw[raw.method.eq('net') & raw.arm.eq('guarded')].copy()
            method='H-net-guarded'
        else:
            take=raw[raw.arm.eq('approved')].copy()
            method='K-approved'
        take['mode']=take['mode'].replace({'transfer':'cross'})
        take=take.set_index(mkeys).sort_index()
        ref=z[z.method.eq(method)].set_index(mkeys).sort_index()
        assert take.index.equals(ref.index)
        np.testing.assert_allclose(take.dice,ref.dice,atol=1e-12)

    rows=[]
    for mode in ['five','cross']:
        for cohort,npats,nt in [('All',71,390),('Omit three',68,347)]:
            sub=z[z['mode'].eq(mode)].copy()
            if cohort!='All':
                sub=sub[~sub.patient.isin(excluded)]
            assert len(sub)==len(spec)*nt and sub.patient.nunique()==npats
            weights=np.random.default_rng(204).multinomial(npats,[1/npats]*npats,size=20000)/npats
            for key,method in spec.items():
                g=sub[sub.method==key]
                assert g.k.nunique()==nt and g.patient.nunique()==npats
                agg=g.groupby('patient',sort=True)[['base','dice','gain']].mean()
                delta=agg.gain.to_numpy()
                lo,hi=np.quantile(weights@delta,[.025,.975])
                loss=g.dice < g.base-.05-1e-12
                restored=(g.base==0)&(g.dice>0)
                # No overlap-only recovery in these rows met even the two
                # precision/recall cutoffs. The additional no-rival criterion
                # can only further restrict this zero count.
                assert not (restored & (2*g.tp>=g.ref) & (2*g.tp>=g.n)).any()
                assert restored.eq(g.rescue).all()
                r=dict(protocol=mode,set=cohort,policy=method,patients=npats,targets=nt,
                       input_dice=g.base.mean(),target_dice=g.dice.mean(),
                       patient_input=agg.base.mean(),patient_dice=agg.dice.mean(),
                       delta=delta.mean(),lo=lo,hi=hi,changed=int(g.changed.sum()),
                       misses=int(g.zero.sum()),restored=int(restored.sum()),strict=0,
                       new_misses=int(g.lost.sum()),loss=int(loss.sum()),
                       high_loss=int(g.harm.sum()),high_n=int(g.high.sum()))
                if cohort=='All':
                    row=control[(control.method==key)&(control.protocol==mode)].iloc[0]
                    for new,old in zip('input_dice target_dice patient_dice delta lo hi changed misses restored new_misses high_loss high_n'.split(),
                                       'base mean patients_mean patients_diff L U changed zero rescue lost harm high'.split()):
                        np.testing.assert_allclose(r[new],row[old],atol=1e-11,rtol=1e-11)
                rows.append(r)
    df=pd.DataFrame(rows)
    out.mkdir(exist_ok=True,parents=True)
    df.to_csv(out/'three_patient_sensitivity.csv',index=False,float_format='%.15g')
    print(df[['protocol','set','policy','target_dice','delta','lo','hi','changed','misses','restored','loss','high_loss','high_n']].to_string(index=False))
    (out/'three_patient_receipt.json').write_text(json.dumps(dict(
        archived_files=files,patients=71,targets=390,omitted_patients=3,omitted_targets=43,
        initial_trigger_targets=4,remaining_patients=68,remaining_targets=347,
        original_target_role_counts=former.role.value_counts().to_dict(),
        later_target_role_counts=roles.loc[flag,'role'].value_counts().to_dict(),
        resamples=20000,seed=204,refit=False,
        result_sha256=digest(out/'three_patient_sensitivity.csv'),
        script_sha256=digest(Path(__file__))),indent=2),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['archive','fit','out']:
        ap.add_argument('--'+name,type=Path,required=True)
    analysis(**vars(ap.parse_args()))

