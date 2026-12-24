"""Reconstruct geometric and six-mask availability. Offline diagnostics only.

Inputs: --source points to the selector's authorized clinical input directory.
--points is a compressed NumPy archive with k, pt, group (per target),
q (all XYZ points in physical millimetres) and ptr (target offsets into q).
--geometry supplies k, pt, shape (XYZ) and affine (3 by 4, voxel-to-mm).
--out is a fresh output directory. All outputs are aggregate counts. Optional
--audit verifies historical inputs and target-level counts before export.
Reference labels are used exclusively to measure coverage after prediction.
Frozen proposals and the individual files are not included in this distribution.
"""
import sys, argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

RADII=np.array([1.4,2.0,2.8,3.8])
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def check(path,expected):
    assert digest(path)==expected,path.name
def read(path):
    return json.loads(path.read_bytes())
def array(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def linear(xyz,shape):
    return np.ravel_multi_index(xyz.T,shape)
def count(d):
    return int(np.asarray(d).sum())
def subgroup(df):
    for key in ['A','B','All']:
        yield key,df[df.group.eq(key)] if key!='All' else df

def spheres(points,orig,s,shape,gt,background):
    """Enumerate physical balls, preserving empty proposals and grid limits."""
    xyz=(points-orig)/s
    bound=np.ceil(RADII[-1]/s+0.5).astype(int)
    offsets=np.indices(2*bound+1).reshape(3,-1).T-bound
    grid=np.rint(xyz).astype(int)[:,None,:]+offsets
    sqdist=np.sum(((grid-xyz[:,None,:])*s)**2,axis=2)
    ii,jj=np.where((sqdist<=RADII[-1]**2)&np.all((grid>=0)&(grid<shape),axis=2))
    ids=linear(grid[ii,jj],shape)
    ds=sqdist[ii,jj]
    yes=np.isin(ids,gt)
    rival=np.isin(ids,background)
    c=np.zeros(len(points),dtype=bool)
    a=np.zeros_like(c)
    best=0.0
    for r in RADII:
        use=ds<=r*r
        n=np.bincount(ii[use],minlength=len(points))
        tp=np.bincount(ii[use & yes],minlength=len(points))
        other=np.bincount(ii[use & rival],minlength=len(points))
        c|=tp>0
        a|=(2*tp>=len(gt))&(2*tp>=n)&(other==0)
        best=max(best,float(np.max((2*tp)/(n+len(gt)))))
    return c.any(),a.any(),best

def run(source,points,geometry,out,audit=None):
    if audit:
        f=audit/'F_identity'
        check(points,read(f/'protocol.json')['sources']['positions.npz'])
        check(geometry,read(audit/'B/geometry_check.json')['geometry'])
        check(f/'coverage.csv',read(f/'score.json')['hashes']['coverage.csv'])
        check(audit/'J_audit/coverage.csv',read(audit/'J_audit/support.json')['coverage'])
        check(audit/'J/reach_diagnostic.csv',read(audit/'J/scored.json')['files']['reach_diagnostic.csv'])
        z0=read(source.parent/'final_fit/seal.json')
        for name in ['coords.npz','prompts.csv']:check(source/name,z0['inputs'][name])
    pos=array(points);g=array(geometry)
    K=pos['k'];P=pos['pt'];G=pos['group']
    assert np.array_equal(K,g['k']) and np.array_equal(P,g['pt'])
    assert len(K)==len(set(K))==390 and len(set(P))==71
    assert pos['ptr'][0]==0 and pos['ptr'][-1]==len(pos['q'])==82744
    assert np.all(np.diff(pos['ptr'])>0)
    sub=pd.read_csv(source/'subgroups.csv').set_index('k')
    assert set(sub.index)==set(K) and np.array_equal(sub.loc[K,'group'],G)
    x=pd.read_csv(source/'prompts.csv')
    x=x[x.role.eq('test')].copy()
    assert set(x.k)==set(K) and len(x)==4680
    x['protocol']=np.where(x.tag.str[0].isin(['A','B']),'cross','five')
    groups={(k,m):d.sort_values('arm') for (k,m),d in x.groupby(['k','protocol'])}
    ref=array(source/'reference.npz')
    hist=array(source/'historical.npz')
    assert set(ref)==set(K)|{'scan_'+p for p in P}
    assert set(hist)=={m+'_'+k for m in ['five','cross'] for k in K}
    with np.load(source/'coords.npz',allow_pickle=False) as data:
        masks={h:data[h] for h in set(x.xyz_sha256)}
    for h,m in masks.items():assert hashlib.sha256(m.tobytes()).hexdigest()==h
    geo=[];evidence=[]
    for t,(k,p,grp) in enumerate(zip(K,P,G)):
        a=g['affine'][t];shape=g['shape'][t]
        s=np.diag(a[:,:3]);orig=a[:,3]
        assert np.allclose(a[:,:3],np.diag(s)) and np.all(s>0)
        q=pos['q'][slice(*pos['ptr'][t:t+2])]
        gt=linear(ref[k],shape)
        scan=linear(ref['scan_'+p],shape)
        assert len(gt)>0 and np.isin(gt,scan).all()
        other=np.setdiff1d(scan,gt)
        distance=np.linalg.norm(q-(ref[k].mean(axis=0)*s+orig),axis=1)
        inside=np.isin(linear(np.rint((q-orig)/s).astype(int),shape),gt)
        hit6=distance<=6
        overlap,qualify,top=spheres(q,orig,s,shape,gt,other)
        d=dict(k=k,patient=p,group=grp,n=len(q),ref=len(gt),near6=hit6.any(),inside=inside.any(),
               simultaneous=(inside&hit6).any(),in_points=count(inside),min_mm=distance.min(),
               sphere_overlap=overlap,sphere_qualifies=qualify,best_ball=top)
        geo.append(d)
        for mode in ['five','cross']:
            row=groups[k,mode]
            assert row.patient.eq(p).all() and row.arm.to_list()==list(range(6))
            assert np.allclose(row[['ox','oy','oz']],orig) and np.allclose(row[['sx','sy','sz']],s)
            targets=[];acceptable=[]
            for h in row.xyz_sha256:
                v=linear(masks[h],shape)
                tp=count(np.isin(v,gt))
                targets.append(tp>0)
                acceptable.append((2*tp>=max(len(gt),len(v))) and not np.isin(v,other).any())
            old=linear(hist[mode+'_'+k],shape)
            evidence.append(dict(**d,mode=mode,initial=not targets[-1],shared=not any(targets),
                    qualified=any(acceptable),old3c_missed=not np.isin(old,gt).any()))
    b=pd.DataFrame(geo)
    e=pd.DataFrame(evidence)
    if audit:
        pc=pd.read_csv(f/'coverage.csv').set_index('k').loc[K]
        jc=pd.read_csv(audit/'J/reach_diagnostic.csv').set_index('k').loc[K]
        for k1,k2 in [('n','n'),('near6','any_hit6'),('inside','any_inside'),('in_points','inside'),('simultaneous','any_both')]:
            assert np.array_equal(b[k1],pc[k2]),k1
        assert np.allclose(b.min_mm,pc.best_distance,atol=1e-5)
        assert np.array_equal(b.sphere_overlap,jc.any_intersect)
        assert np.array_equal(b.sphere_qualifies,jc.any_meet_both)
        assert np.allclose(b.best_ball,jc.best_dice)
        audit_s=pd.read_csv(audit/'J_audit/coverage.csv')
        for mode in ['five','cross']:
            z=audit_s[audit_s['mode'].eq(mode)&audit_s.stage.eq('all')].set_index('k').loc[K]
            assert np.array_equal(b.sphere_qualifies,z.can_strict)
            assert np.array_equal(b.sphere_overlap,z.can_overlap)
    bank=[];bridge=[]
    for scope,s in subgroup(b):
        bank.append(dict(stratum=scope,patients=s.patient.nunique(),targets=len(s),points=count(s.n),
              within_6mm=count(s.near6),in_mask=count(s.inside),same_point_both=count(s.simultaneous),
              ball_overlap=count(s.sphere_overlap),ball_qualifies=count(s.sphere_qualifies)))
    for m in ['five','cross']:
        for scope,s in subgroup(e[e['mode'].eq(m)]):
            initial=s[s.initial]
            shared=s[s.shared]
            bridge.append(dict(protocol=m,stratum=scope,targets=len(s),six_qualifying=count(s.qualified),
                initial_misses=len(initial),with_overlap=len(initial)-len(shared),
                with_qualifying=count(initial.qualified),shared=len(shared),
                shared_with_near=count(shared.near6),shared_with_inside=count(shared.inside),
                shared_with_ball_overlap=count(shared.sphere_overlap),
                shared_with_qualifying_ball=count(shared.sphere_qualifies)))
    old=e[e.old3c_missed]
    assert len(old)==4 and old.k.nunique()==2 and old.shared.all()
    assert len(e)==780 and [r['shared'] for r in bridge if r['stratum']=='All']==[12,11]
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('bank',bank),('bridge',bridge)]:
        df=pd.DataFrame(rows)
        df.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
        print(df.to_string(index=False))
    print('Historical residuals, both protocols:')
    print(old[['ref','n','min_mm','in_points','sphere_qualifies','best_ball','shared']].drop_duplicates().to_string(index=False))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','points','geometry','out','audit'):
        ap.add_argument('--'+arg,type=Path,required=arg!='audit')
    run(**vars(ap.parse_args()))

