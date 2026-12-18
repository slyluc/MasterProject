"""Checks for the measured rates, validation split and spatial weighting."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis import measure_model as M


def run(seed, S, P, A):
    return {"base_seed": seed, "alpha": .0125, "gamma": .03, "p": .3, "rule": 6,
            "active": np.asarray(A), "record": {
                "tracked_timesteps": np.arange(len(S)) * 10_000, "track_every": 10_000,
                "diversity_history": np.asarray(S), "patch_history": np.asarray(P)}}


def fixture():
    # The four columns vary independently within each seed and one supported S band.
    A = np.tile([0., 0, 50, 100, 150, 200], 40)
    F = np.tile([9, 11, 12, 9, 8, 10], 40)
    seed = np.repeat(np.arange(4), 60)
    rates = M.design(F, A) @ np.array([[.2, 1], [.03, -.4], [-.2, 0], [-.1, -3]])
    S = np.tile(np.repeat([11, 14, 18], 20), 4)
    return np.rec.fromarrays([seed, S, F, A, *rates.T],
                             names="seed,S,F,A,dS,dI")


class MeasureTests(unittest.TestCase):
    def test_intervals_use_left_activity_and_never_join_runs(self):
        a = run(1, [2, 3, 5], [4, 9, 10], [0, 55, 80])
        b = run(2, [20, 10, 4], [40, -1, 8], [0, 70, 0])
        x = M.intervals([a, b])
        np.testing.assert_array_equal(x.A, [0, 55])
        np.testing.assert_allclose(M.responses(x) * 3.75, [[1, 4], [2, -1]])
        np.testing.assert_allclose(M.responses(M.intervals([a], lag=2)) * 7.5, [[3, 3]])
        self.assertRaises(ValueError, M.intervals, [a, dict(b, p=.25)])
        self.assertRaises(ValueError, M.intervals, [a], lag=0)

    def test_activity_jump_slope_and_missing_support(self):
        x = fixture()
        rows = M.fit(x, active=True)
        np.testing.assert_allclose(M.predict(rows, 15, 10, 0), [.2, 1])
        np.testing.assert_allclose(M.predict(rows, 15, 10, 100), [-.1, -2])
        self.assertTrue(np.isnan(M.predict(rows, 15, 9, np.nan)).all())
        self.assertTrue(np.isnan(M.predict(rows, 20, 10, 0)).all())
        self.assertEqual(M.fit(x[x.seed < 2]), [])

    def test_holdout_seed_is_excluded_and_scores_use_common_rows(self):
        x = fixture()
        x.A[-1] = np.nan
        x.dS[x.seed == 0] += 12
        results = M.cross_validate(x)
        np.testing.assert_allclose(results["S, F, A"][x.seed == 0, 0], x.dS[x.seed == 0]-12,
                                   atol=1e-12)
        results["S, F, A"][0] = np.nan
        use, _ = M.skill(x, results)
        self.assertEqual(use.sum(), len(x)-2)

    def test_patch_counts_use_wrapping_and_weight_by_area(self):
        # Species 1 wraps horizontally. Species 2 has two disconnected patches.
        lattice = np.array([[1, 2, 1, 1], [-1, -1, -1, -1], [1, -1, 2, 1]])
        counts, weights = M.patch_mix(lattice)
        np.testing.assert_array_equal(counts, [1, 2])
        np.testing.assert_allclose(weights, [5/7, 2/7])

    def test_smooth_fit_and_table_reproduce_known_rates(self):
        x = fixture()
        # A linear species response to S(F-10) and a constant island cost per active bond.
        x.dS = .1 + .02*(x.F-10)*x.S/100 - .3*(x.A>0)
        fitted = M.smooth_fit(x)
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "coefficients.csv"
            M.export_fits(output, {(.30, .03): {"smooth": fitted}})
            coef = M.coefficients(path=output)
            self.assertRaises(ValueError, M.coefficients, .1, .03, output)
        prediction = M.smooth_rates(coef, x.S, x.S*(x.F-1), x.A)
        np.testing.assert_allclose(prediction, M.responses(x), atol=1e-10)
        self.assertTrue(np.isnan(M.smooth_rates(coef, 0, 5, 0)).all())
        self.assertTrue(np.isnan(M.smooth_rates(coef, 11, 5, np.nan)).all())
