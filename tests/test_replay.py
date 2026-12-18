"""Topology, sequential replay, controlled introductions and model accounting."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis import relay_events as E, relay_model as R
import sim_modules as MS
from tools import run_replay as runner


def lattice():
    grid = np.full((5, 6), -1, np.int32)
    grid[1, 1:4] = 1
    grid[3, 1:3] = 1
    grid[2, 1:4] = 2
    return grid


def trace(*entries):
    return np.array([(i, u, v) for i, (u, v) in enumerate(entries)], dtype=np.int64)


class EventTests(unittest.TestCase):
    def test_persistent_cut_miss_and_distinct_contacts(self):
        # The newcomer separates the first horizontal patch into two.
        grid = lattice()
        table, after, growth, joins = E.score(grid, trace((-1, 8)))
        s = table[0]
        self.assertEqual((s[E.PATCHES], s[E.REACHED], s[E.CLEARED]), (2, 1, 0))
        self.assertEqual((s[E.PIECES], s[E.ERASED], s[E.EXTINCT]), (1, 0, 0))
        self.assertEqual((s[E.EXPOSED], s[E.THIRD]), (1, 1))
        self.assertEqual((growth, joins), (0, 0))
        self.assertEqual(MS.count_patches(after), 5)

    def test_temporary_split_is_not_persistent(self):
        table, _, _, _ = E.score(lattice(), trace((-1, 8), (8, 7), (8, 9)))
        self.assertEqual(len(table), 1)
        self.assertEqual(tuple(table[0, [E.PIECES, E.ERASED, E.EXTINCT, E.EXPOSED]]), (0, 1, 0, 1))

    def test_relay_parent_and_extinction_once(self):
        # 3 takes a site from 1, then 2 takes that last site from 3.
        table, _, _, _ = E.score(lattice(), trace((-1, 8), (14, 8)))
        self.assertEqual(table[:, E.PARENT].tolist(), [-1, 0])
        self.assertEqual(table[:, E.CHILDREN].tolist(), [1, 0])
        self.assertEqual(table[:, E.EXTINCT].tolist(), [0, 1])
        self.assertEqual(table[:, E.PIECES].tolist(), [1, 0])
        with self.assertRaises(ValueError):
            E.score(lattice(), trace((14, 8)))

    def test_contested_prey_has_one_death_and_two_roots(self):
        grid = np.full((3, 4), -1, np.int32)
        grid[1, 1:3] = 1
        table, _, _, _ = E.score(grid, trace((-1, 5), (-2, 6)))
        self.assertEqual(table[:, E.CONTESTED].sum(), 2)
        self.assertEqual(table[:, E.ERASED].sum(), 1)
        self.assertEqual(table[:, E.EXTINCT].sum(), 1)
        self.assertEqual(table[:, E.PARENT].tolist(), [-1, -1])

    def test_new_ground_survives_loss_of_original_patch(self):
        # Newcomer 3 spreads to sites 7 and 8. Species 2 takes site 7,
        # 3 spreads to site 9, then 2 takes its other original site 8.
        grid = lattice()
        table, _, growth, joins = E.score(grid, trace((-1, 7), (7, 8), (13, 7),
                                                     (8, 9), (14, 8)))
        self.assertEqual((growth, joins), (1, 0))
        self.assertEqual(table[1, E.ERASED], 1)
        self.assertEqual(table[1, E.EXTINCT], 0)

    def test_first_draw_shared_and_single_invader_replaces_founder(self):
        grid = np.ones((8, 9), np.int32)
        G = np.zeros((1, 1), np.uint8)
        logs = []
        for n in (1, 2):
            buffer = np.empty((500, 3), np.int64)
            (after, H), events = E.burst(grid, G, 0., np.random.default_rng(42), n, buffer, 400, 100)
            self.assertEqual(len(H), n)
            self.assertEqual(len(np.unique(events[:n, 2])), n)
            self.assertTrue(np.all(events[:n, 1] < 0))
            self.assertEqual(MS.count_boundaries(after, H, list(range(1, n+1)))[1], 0)
            self.assertFalse(MS._has_forbidden_directed_cycle(H, 6))
            logs.append(events.copy())
        self.assertEqual(logs[0][0, 2], logs[1][0, 2])
        self.assertTrue((grid == 1).all())

    def test_relaxation_cap_is_censored(self):
        grid = np.ones((5, 6), np.int32)
        outcome = E.burst(grid, np.zeros((1, 1), np.uint8), .03,
                          np.random.default_rng(1), 1, np.empty((3,3), np.int64), 1, 100)
        self.assertIsNone(outcome)

    def test_logged_and_unlogged_replay_are_identical(self):
        state = MS.SimulationConfig(L_col=10, L_row=9, D=1, gamma=.12, alpha=.3, T=200,
                                    track_every=10, seed=7, max_forbidden_cycle_length=6).run_main()
        ref = MS.simulation_from_state(state, .12, .3, 1500, track_every=1500)
        end, complete, meta = E.archive_replay(state, 1500, np.empty((100_000, 3), np.int64))
        self.assertGreater(meta["arrivals"], 10)
        self.assertGreater(len(complete), 0)
        self.assertEqual(end["rng_state"], ref["rng_state"])
        for field in ("lattice", "Gamma", "current_species", "newest_species", "diversity_history"):
            np.testing.assert_array_equal(end[field], ref[field])
        for before, events in complete:
            runner.record([], [], "archive", 0, before, events)
        with self.assertRaisesRegex(RuntimeError, "buffer full"):
            E.archive_replay(state, 1500, np.empty((2,3), np.int64))

    def test_accounting_uses_actual_arrivals_and_missing_breaks(self):
        grid = np.ones((1, 2), np.int32)
        rows, sweeps = [], []
        runner.record(rows, sweeps, "batch", 0, grid, trace((-1, 0), (-2, 1)))
        ep = np.asarray(rows, dtype=E.EPISODE_DTYPE)
        v = R.totals(ep, np.vstack(sweeps))[0]
        rates = dict(gamma=.03, **R.rates(v, .03))
        self.assertTrue(np.isnan(rates["b"]))
        self.assertEqual(rates["m"], 0)
        np.testing.assert_allclose(R.predict(rates), [.5, 0])
        key = (.3, .03, "batch", 1, 1)
        results = list(R.validation({key: {1:v, 2:v, 3:v}}, minimum=2))
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["test_arrivals"], 2)

    def test_reproducibility_and_exact_low_threshold(self):
        base = dict(lattice=np.ones((5, 6), np.int64), Gamma=np.zeros((1,1), np.uint8),
                    current_species=[1], max_cycle_rejection_attempts=1000)
        rec = dict(seed=77, t=0, gamma=.03, S=1, P=1)
        plan = dict(seed=1, mode="quasi", bursts=15, cap=1000, low_s=1, batch=2, founders=2)
        one = runner.simulate(base, rec, plan, 0)
        two = runner.simulate(base, rec, plan, 0)
        for key in ("episodes", "sweeps", "censored"):
            np.testing.assert_array_equal(one[key], two[key])
        ep = one["episodes"]
        self.assertEqual(ep[4]["arm"], "control")
        self.assertEqual(ep[5]["arm"], "batch")
        self.assertTrue((ep["S"][ep["arm"] == "single"] > 1).all())
        self.assertTrue((ep["arrivals"][ep["arm"] == "batch"] == 2).all())

    def test_report_rejects_missing_or_foreign_task(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            (path/"plan.json").write_text(json.dumps({"replicas":1, "starts":[dict(p=.3, gamma=.03,
                                                       seed=1, t=0)]}))
            (path/"results").mkdir()
            with self.assertRaisesRegex(ValueError, "Missing task"):
                R.collect(path)
            np.savez(path/"results/0000000.npz", task=0, plan="different")
            with self.assertRaisesRegex(ValueError, "Unexpected result"):
                R.collect(path)
