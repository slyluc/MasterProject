import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import sim_modules as MS
from tools import run_low_gamma_pairs as R
from tools.check_cycle_rejection import shortest_cycle


class EventKernel(unittest.TestCase):
    def test_single_arrivals_match_the_original_kernel(self):
        """Independent seeds, same distribution of S and patches at several times."""
        for p, rule in ((0.0, 0), (0.1, 6)):
            old, new = [], []
            for seed in range(500):
                state = MS.percolation_simulation(
                    L_col=16, L_row=16, D=1, gamma=.15, alpha=2., T=120, p=p, track_every=40,
                    seed=seed, max_forbidden_cycle_length=rule or None)
                old.append([*state["diversity_history"][1:], MS.count_patches(state["lattice"])])
                r = R.run_one(p, .15, rule, 10_000+seed, 120, every=40, low_s=0, side=16, alpha=2.)
                self.assertEqual(r["paired_events"], 0)
                new.append([*r["diversity_history"][1:], r["patch_history"][-1]])
            old, new = np.array(old, float), np.array(new, float)
            for f in (lambda x: x, lambda x: (x - x.mean(0))**2):
                a, b = f(old), f(new)
                z = (a.mean(0)-b.mean(0)) / np.sqrt((a.var(0)+b.var(0))/500)
                self.assertLess(np.abs(z).max(), 4, (p, rule, z))

    def test_final_state_is_consistent(self):
        for p, rule in ((0.0, 0), (0.1, 6)):
            for seed in range(20):
                r = R.run_one(p, .1, rule, seed, 200, every=50, low_s=10, side=20, alpha=4.)
                grid, G = r["lattice"], r["Gamma"]
                self.assertEqual(r["diversity_history"][-1], len(G))
                np.testing.assert_array_equal(np.unique(grid[grid > 0]), np.arange(1, len(G)+1))
                self.assertEqual(r["patch_history"][-1], MS.count_patches(grid.reshape(20, 20)))
                a, b = np.repeat(grid[:, None], 4, 1), grid[R.neighbours(20)]
                ok = (a > 0) & (b > 0) & (a != b)
                self.assertEqual(r["open_invasions"], G[a[ok]-1, b[ok]-1].sum())
                if rule:
                    self.assertIsNone(shortest_cycle(G))

    def test_pairs_escape_one_species(self):
        def ends(low_s):
            finals = []
            for seed in range(60):
                r = R.run_one(0., .03, 6, seed, 2000, every=2000, low_s=low_s, side=16, alpha=.02)
                if r["arrival_events"] == 1:
                    finals.append(r["diversity_history"][-1])
            return finals
        single, pair = ends(0), ends(10)
        self.assertGreater(len(single), 5)
        self.assertEqual(set(single), {1})
        self.assertGreater(np.mean(np.array(pair) == 2), .5)

    def test_run_resumes_and_splits_settings_evenly(self):
        self.assertEqual(len({R.name(*s, 0) for s in R.SETTINGS}), 12)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "runs").mkdir()
            R.job(out, R.SETTINGS[0], 0, 10_000, 10)
            first = np.load(out / "runs" / R.name(*R.SETTINGS[0], 0))
            again = R.run_one(*R.SETTINGS[0], first["seed"].tolist(), 10_000)
            np.testing.assert_array_equal(first["lattice"], again["lattice"])
            first.close()
            R.report(SimpleNamespace(out=out))
            self.assertTrue((out / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
