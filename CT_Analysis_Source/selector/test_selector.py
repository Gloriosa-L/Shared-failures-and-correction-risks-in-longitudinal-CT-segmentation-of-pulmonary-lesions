"""Contract and integration tests using fabricated points and masks only."""
import contextlib
import io
import itertools
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import train, inputs, decisions, FEATURES
from evaluate import evaluate, bounds, dice, edit_gain, holm, remeasure
from synthetic import build
from selector import make_features
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


class Contracts(unittest.TestCase):
    def test_bounds(self):
        masks = [frozenset((1,2,4)), frozenset((2,3,4)), frozenset((1,3,4))]
        truth = frozenset((1,2,3,5))
        b = bounds(masks,truth)
        possible = [frozenset((4,)+subset) for n in range(4)
                    for subset in itertools.combinations((1,2,3),n)]
        self.assertEqual(b['common_fp'],1)
        self.assertAlmostEqual(b['best_disagreement'],max(dice(m,truth) for m in possible))
        self.assertGreater(b['best_disagreement'],b['best_whole'])

    def test_edit_gain(self):
        m, y = {1,2,5}, {2,3,6}
        for add, remove in [({3},set()),(set(),{1}),({3,4},{2}),({6},{1,5})]:
            self.assertAlmostEqual(edit_gain(m,y,add,remove),dice((m|add)-remove,y)-dice(m,y))
        with self.assertRaises(ValueError):
            edit_gain(m,y,{1},set())
        with self.assertRaises(ValueError):
            dice(m,set())

    def test_action_ablation(self):
        n = np.ones((6,6))
        x = dict(n=n.copy(),active=n.astype(bool),prior=n.copy(),rival=0*n,share=n.copy())
        p = dict(harm=0*n,gain=0*n)
        p['gain'][:,0] = 0.25
        x['rival'][0,0] = 1
        x['share'][1,0] = 0
        p['harm'][2,0] = 0.5
        p['gain'][3,0] = 0.03
        x['n'][4,0] = 0
        picks = decisions(x,p)
        self.assertEqual(picks['IRH111'].tolist(),[5,5,5,5,5,0])
        self.assertEqual(picks['IRH011'][0],0)
        self.assertEqual(picks['IRH101'][1],0)
        self.assertEqual(picks['IRH110'][2],0)
        self.assertEqual(picks['unchanged'].tolist(),[5]*6)

    def test_adjustment(self):
        np.testing.assert_allclose(holm([0.007,0.003,0.03,0.99]),[0.021,0.012,0.06,0.99])

    def test_reject_contaminated_roles(self):
        with TemporaryDirectory() as d:
            root = Path(d)/'input'
            build(root,n=10)
            x = pd.read_csv(root/'prompts.csv')
            x.loc[0,'role'] = 'train_oof'
            x.to_csv(root/'prompts.csv',index=False)
            with self.assertRaises(AssertionError):
                inputs(root)

    def test_duplicate_masks_and_rival(self):
        with TemporaryDirectory() as d:
            root = Path(d)/'input'
            build(root,n=10)
            x, seed = inputs(root)
            f = make_features(x[FEATURES],root,seed,6)
            self.assertTrue(f['active'][:,5].all())
            self.assertFalse(f['active'][:,0].any())  # always duplicated in arm 4
            self.assertEqual(f['rival'].max(),1)

    def test_end_to_end(self):
        with TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            src, fitted, out = root/'input', root/'fit', root/'result'
            build(src)
            # Training must run without any evaluation reference masks.
            hidden = (src/'reference.npz').read_bytes()
            (src/'reference.npz').unlink()
            train(src,fitted)
            (src/'reference.npz').write_bytes(hidden)
            summary = evaluate(src,fitted,out)
            self.assertEqual(len(summary['factorial']),16)
            self.assertTrue(summary['metrics'].patients.eq(30).all())
            self.assertTrue(summary['metrics'].targets.eq(60).all())
            self.assertTrue(summary['metrics'].small_n.gt(0).all())
            self.assertTrue(summary['metrics'].tiny_n.gt(0).all())
            self.assertTrue(summary['coverage'].shared_misses.eq(0).all())
            with (fitted/'predictions.csv').open('ab') as f:
                f.write(b' ')
            with self.assertRaises(AssertionError):
                remeasure(src,fitted)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
