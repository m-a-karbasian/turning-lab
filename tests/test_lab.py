import json
import unittest
import numpy as np

from turning.models import generate, geometry, basis, LO, HI, ols
from turning.search import mrr, ranks, optimize
from turning.study import ROOT, shapley, metrics


class LabTests(unittest.TestCase):
    def test_units(self):
        x = np.array([[100., .2, 1.5, .8]])
        self.assertAlmostEqual(mrr(x)[0], 30.)
        self.assertAlmostEqual(geometry(x)[0], 1.5625)

    def test_simulation(self):
        x, y = generate()
        self.assertTrue(((x >= LO) & (x <= HI)).all())
        self.assertTrue((y > 0).all())
        np.testing.assert_array_equal(y, generate()[1])

    def test_linear_fit(self):
        x, _ = generate(100)
        y = x @ np.array([.03, 1., 2., 3.])+2
        pred = ols(x[:70], y[:70])(x[70:])
        self.assertAlmostEqual(metrics(y[70:], pred)['r2'], 1.)

    def test_shap_additivity_and_dummy(self):
        x, _ = generate(20)
        base, phi = shapley(geometry, x, x[:6])
        np.testing.assert_allclose(base+phi.sum(1), geometry(x))
        np.testing.assert_allclose(phi[:, [0, 2]], 0, atol=1e-12)

    def test_front_sort(self):
        cost = np.array([[0, 2], [1, 1], [2, 0], [2, 1], [3, 3]])
        rank, crowd = ranks(cost)
        np.testing.assert_array_equal(rank, [0, 0, 0, 1, 2])
        self.assertTrue(np.isinf(crowd[0]))

    def test_search_bounds(self):
        x = optimize(geometry, size=24, generations=5)
        self.assertTrue(((x >= LO) & (x <= HI)).all())
        self.assertTrue((np.diff(mrr(x)) >= 0).all())
        self.assertTrue((np.diff(geometry(x)) >= -1e-10).all())

    def test_saved_holdout(self):
        result = json.loads((ROOT/'results/metrics.json').read_text())
        x, y = generate()
        idx = np.random.default_rng(9).permutation(len(y))[-180:]
        pred = basis(x[idx]) @ result['weights']
        self.assertAlmostEqual(metrics(y[idx], pred)['rmse'], result['test']['Hybrid']['rmse'])
        self.assertAlmostEqual((abs(y[idx]-pred) <= result['interval']).mean(), result['coverage'])
        self.assertTrue(np.isfinite(list(result['test']['Hybrid'].values())).all())

    def test_group_separation(self):
        a = np.loadtxt(ROOT/'results/iron_predictions.csv', delimiter=',', skiprows=1)
        self.assertEqual(a.shape, (18, 6))
        groups = np.unique(a[:, 1:3], axis=0)
        self.assertEqual(len(groups), 9)
        for pair in groups:
            mask = (a[:, 1:3] == pair).all(1)
            self.assertEqual(mask.sum(), 2)
            fit = ols(a[~mask, :3], a[~mask, 3])
            np.testing.assert_allclose(fit(a[mask, :3]), a[mask, 4], atol=1e-7)

    def test_calibration(self):
        x, y = generate()
        ids = np.random.default_rng(9).permutation(len(y))
        fit = np.linalg.lstsq(basis(x[ids[:720]]), y[ids[:720]], rcond=None)[0]
        cal = ids[900:1020]
        err = abs(basis(x[cal])@fit-y[cal])
        ref = json.loads((ROOT/'results/metrics.json').read_text())
        self.assertAlmostEqual(sorted(err)[108], ref['interval'])


if __name__ == '__main__':
    unittest.main()
