"""Generate geometric test fixtures. No empirical CT measurements are simulated."""
import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pandas as pd


def canonical(points):
    return np.array(sorted(set(points), key=lambda q:q[::-1]), dtype='<i8').reshape(-1,3)


def sphere(x, y, z, radius):
    return {(x+i,y+j,z+k) for i,j,k in itertools.product(range(-3,4), repeat=3)
            if i*i+j*j+k*k <= radius**2}


def build(source, n=30):
    source.mkdir(parents=True, exist_ok=False)
    groups, seeds, records = [], [], []
    masks, refs, labels = {}, {}, {}
    for subject in range(n):
        patient = f'person_{subject:03d}'
        group = 'AB'[subject % 2]
        y, z = 8 + subject, 10
        scan = set()
        for lesion in range(2):
            k = f'demo_{subject:03d}_{lesion}'
            x = 8 + lesion * 21
            radius = 1 + (subject + lesion) % 3
            reference = sphere(x,y,z,radius)
            scan.update(reference)
            refs[k] = canonical(reference)
            groups.append([k,group,int(subject % 3 != 0)])
            seeds.append([k,x,y,z])
            for fold in '01234AB':
                if fold.isdigit():
                    test, cal = subject % 5 == int(fold), (subject + 1) % 5 == int(fold)
                else:
                    test, cal = group == fold, subject % 5 == 0
                role = 'test' if test else 'cal' if cal else 'train_oof'
                tag = fold + '_' + (str(subject % 3) if role == 'train_oof' else '-1')
                offset = (subject + lesion + ord(fold)) % 7
                for arm, step in enumerate((0,-1,2,1,0,0)):
                    px = x + step
                    if arm == 5 and offset in [1,2,3]:
                        px = 37-x if offset == 1 else x+1
                    if arm == 2 and offset == 2:
                        px = 37-x
                    r = 1 if arm == 1 else radius
                    if px == 37-x:
                        r = 1 + (subject + 1 - lesion) % 3
                    q = set() if (arm==5 and offset==0) else sphere(px,y,z,r)
                    a = canonical(q)
                    h = hashlib.sha256(a.tobytes()).hexdigest()
                    masks[h] = a
                    records.append([tag,k,patient,role,arm,len(q),h,0,0,0,1,1,1,px,y,z,px,y,z])
                    if not test:
                        d = 2*len(q & reference)/(len(q)+len(reference))
                        labels.setdefault((fold,role),[]).append([k,arm,d])
        refs['scan_'+patient] = canonical(scan)
    def table(name, rows, cols):
        pd.DataFrame(rows, columns=cols.split()).to_csv(source / (name+'.csv'), index=False)
    table('prompts',records,'tag k patient role arm n xyz_sha256 ox oy oz sx sy sz x y z cx cy cz')
    table('baseline',seeds,'k bx by bz')
    table('subgroups',groups,'k group high')
    for (tag,role), rows in labels.items():
        table(tag+'_'+role, rows, 'k arm dice')
    np.savez_compressed(source / 'coords.npz', **masks)
    np.savez_compressed(source / 'reference.npz', **refs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
