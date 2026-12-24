"""Check the supplied workbook against aggregate evidence only. No scans required."""
from pathlib import Path
import csv, math
import openpyxl
from scipy.stats import binomtest
base=Path(__file__).resolve().parent
w=openpyxl.load_workbook(base/'Supplementary_statistics.xlsx',data_only=True)
s1,s2=w['Table S1'],w['Table S2']
def same(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-13),(a,b)
pairs=[]
for row in list(s1.values)[5:37]:
    better,worse,reported,adjusted=row[5:9]
    n=better+worse
    p=binomtest(better,n).pvalue if n else 1
    same(p, reported)
    pairs.append((p,adjusted))
prev=0
for i,(p, adjusted) in enumerate(sorted(pairs)):
    prev=max(prev,min(1,p*(len(pairs)-i)))
    same(adjusted, prev)
print('S1. Checked 32 two-sided exact tests. Smallest Holm-adjusted p =',min(r[1] for r in pairs))
def read(name):
    with (base/'selector/expected'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
m={(r['mode'],r['method']):r for r in read('metrics.csv')}
p={(r['mode'],r['method']):r for r in read('paired.csv') if r['reference']=='unchanged'}
for start,cols,data in [(9,'change mean patient small tiny empty',m),
                        (29,'zero nonempty_zero rescue overlap_recall_precision50 bad_fill newzero',m),
                        (50,'harm fn fp risk_brier',m),
                        (72,'diff lo hi pos neg p loo_min loo_max',p)]:
    seen=set()
    for row in list(s2.values)[start-1:start+15]:
        key=({'Cross-group':'cross','Five-fold':'five'}[row[1]],row[2])
        vals=[row[3],*row[6:9]] if start==50 else row[3:]
        assert key not in seen
        seen.add(key)
        for i,c in enumerate(cols.split()):
            same(vals[i],data[key][c])
    assert len(seen)==16
print('S2. Checked 16 configurations against 24 fields each. The two legacy comparison columns are outside this replay.')
for n in range(3,8):
    path=base/('selector/expected/factorial.csv' if n==3 else f'sensitivity/S{n}.csv')
    with path.open(encoding='utf-8-sig') as f:
        data=list(csv.reader(f))[1:]
    table=list(w[f'Table S{n}'].values)[5:]
    assert len(data)==len(table)
    for row,source in zip(table,data):
        assert len(row)==len(source)
        for x,y in zip(row,source):
            if isinstance(x,str):
                assert x==y
            else:
                same(x,y)
    if n==3:
        raw=[]
        for r in table:
            p=binomtest(r[5],r[5]+r[6]).pvalue if r[5]+r[6] else 1.0
            same(p,r[7])
            raw.append((p,r[10]))
        prev=0.
        for i,(p,q) in enumerate(sorted(raw)):
            prev=max(prev,min(1.,(len(raw)-i)*p))
            same(prev,q)
    if n==4:
        for r in table:
            same(r[2]/r[3],r[4])
            assert r[5]<=r[4]<=r[6] and r[7]<=r[8]<=71 and r[9]<=20000
    if n==5:
        keep={r[0]:r for r in table if r[1]=='keep'}
        for r in table:
            assert r[9]==keep[r[0]][9]-r[10]+r[11]
            same(r[4]-keep[r[0]][4],r[5])
            if r[1].startswith('IRH'):
                for i,key in ((2,'change'),(3,'mean'),(4,'patient'),(8,'empty'),(9,'zero'),(10,'rescue'),(11,'newzero'),(12,'any_large_loss'),(13,'harm'),(14,'current_high_loss')):
                    same(r[i],m[r[0],r[1]][key])
    if n==6:
        for r in table:
            z=m[r[0],'IRH111']
            assert r[13]<=r[14]<=r[8]<=r[2] and r[10]<=r[7]-r[9]
            same(r[9],float(z['fp'])+float(z['nonempty_zero'])-float(z['fn']))
    if n==7:
        for r in table:
            same(r[2]-r[7]*r[8],r[9])
            same(r[2]+r[7]*r[8],r[10])
            if r[1]=='edit': assert r[9]<=0<=r[10]
        for i in range(0,12,3):
            same(table[i][2]+table[i+1][2],table[i+2][2])
    print(f'S{n}. Checked {len(table)} rows.')


for ix,name in enumerate(('harm_intervals','bank','bridge','harm_ablation','harm_losses','three_patient_sensitivity'),8):
    with (base/'sensitivity'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as inp:
        rows=list(csv.reader(inp))[1:]
    vals=list(w['Table S'+str(ix)].values)[5:]
    assert len(rows)==len(vals)
    for rr,vv in zip(rows,vals):
        assert len(rr)==len(vv)
        for a,b in zip(rr,vv):
            if isinstance(b,(float,int)): same(a,b)
            else: assert a==b,(a,b)
    if ix==9:
        assert list(vals[2][1:])==[71,390,82744,382,381,376,388,287]
        assert all(x+y==z for x,y,z in zip(vals[0][1:],vals[1][1:],vals[2][1:]))
    if ix==10:
        for r in vals: assert r[4]==r[5]+r[7] and r[6]<=r[5] and r[11]<=r[10]<=r[7]
    if ix==12:
        for r in vals: same(r[7]-r[6],r[8])
    if ix==13:
        for r in vals: same(r[8]-r[7],r[9])
    print('S%d. Checked %d rows against %s.csv.'%(ix,len(rows),name))


import scipy.stats as stats
for ix,name in [(14,'attrition'),(15,'status')]:
    with (base/'sensitivity'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as inp:
        rows=list(csv.reader(inp))[1:]
    vals=list(w['Table S'+str(ix)].values)[5:]
    assert len(rows)==len(vals)
    for rr,vv in zip(rows,vals):
        assert len(rr)==len(vv)
        for a,b in zip(rr,vv):
            if isinstance(b,(float,int)):same(a,b)
            else:assert a==b,(a,b)
    print('S%d. Checked %d rows against %s.csv.'%(ix,len(rows),name))
s14={(r[0],r[1]):r for r in list(w['Table S14'].values)[5:]}
s15={(r[0],r[1]):r for r in list(w['Table S15'].values)[5:]}
s11={(r[0],r[1]):r for r in list(w['Table S11'].values)[5:]}
for p in ('five','cross'):
    a,b,c=[s15[p,txt] for txt in ('Missed','Overlapping','All')]
    d=s11[p,'IRH111']
    assert (a[2],a[3],a[4])==(s14[p,'total'][2],s14[p,'total'][3],s14[p,'total'][8])
    assert c[2]==390 and c[3]==71
    assert (c[4],a[2],c[9],c[10],c[11],c[12],c[13])==tuple(d[2:9])
    for idx in [2,4,6,7,8,9,10,11,12,13]:
        assert a[idx]+b[idx]==c[idx]
    for r in (a,b,c):assert sum(r[6:9])==r[4] and r[13]<=r[12]<=r[8]
    for idx in (2,4,5,6,7,8):
        assert s14[p,'shared'][idx]+s14[p,'all_overlap'][idx]==s14[p,'total'][idx]
        assert sum(r[idx] for (k,x),r in s14.items() if k==p and x not in ['shared','total','all_overlap'])==s14[p,'all_overlap'][idx]
    ci=stats.binomtest(a[14],a[3]).proportion_ci(method='exact')
    print(p,'recovery among patients with initial misses',a[14],a[3],ci)
    assert a[14]==0
    same(ci.high,1-.025**(1/a[3]))
