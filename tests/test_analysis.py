"""Small synthetic histories exercising the same data path as both notebooks."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis import campaign_runs as C, model_data as D, switch_features


def series(S, P):
    return {"alpha": .0125, "gamma": .03, "p": .3, "rule": 6,
            "record": {"diversity_history": np.array(S), "patch_history": np.array(P),
                       "tracked_timesteps": np.arange(len(S)) * 10_000, "track_every": 10_000}}


class AnalysisTests(unittest.TestCase):
    def test_moments_never_cross_runs_or_missing_patches(self):
        a = series([2, 3, 5], [4, 9, 10])
        b = series([20, 10, 4], [40, -1, 8])
        count, seeds, mean, cov = D.moments([a, b], [1, 30], [1, 5])
        self.assertEqual((count.item(), seeds.item()), (2, 1))
        changes = [[1, 1, 4], [2, -1, -1]]
        np.testing.assert_allclose(mean[0, 0], np.mean(changes, axis=0) / 3.75)
        np.testing.assert_allclose(cov[0, 0], np.cov(changes, rowvar=False) / 3.75)
        self.assertRaises(ValueError, D.moments, [a, dict(b, p=.2)], [1, 30], [1, 5])

    def test_frozen_boundaries_align_on_time_and_never_fill_missing_rows(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            (path / "boundaries.csv").write_text(
                "timestep,frozen,active,contact\n10000,1,1,2\n10000,2,1,3\n30000,8,2,10\n")
            record = series([1, 2, 2, 3], [1, 3, 4, 5])["record"]
            frozen = D.frozen_length(path, dict(record, lattice_shape=(2, 4)))
            np.testing.assert_allclose(frozen, [0, 2/16, np.nan, 8/16])
            self.assertIsNone(D.boundary_states([{"frozen": frozen}])[0])

    def test_zero_boundary_mode_and_censored_last_spell(self):
        run = series(np.ones(1500), np.ones(1500))
        run["frozen"] = np.repeat([0., .05, 0.], 500)
        bounds, key = D.boundary_states([run])
        np.testing.assert_allclose(bounds, [.005, .025])
        spells = D.spells([run], bounds, key)
        self.assertEqual(spells["high"].tolist(), [True, False])
        self.assertEqual(spells["ended"].tolist(), [True, False])
        self.assertTrue(np.all(spells["transit"] > 0))
        self.assertIsNone(D.boundary_states([{"frozen": np.zeros(100)}])[0])

    def test_establishment_counts_early_deaths_and_excludes_late_arrivals(self):
        sample = {"timestep": np.arange(5) * 1000, "introduced": np.array([1, 3, 3, 3, 4]),
                  "offsets": np.array([0, 1, 2, 3, 4, 5]), "species_id": np.array([1, 3, 3, 3, 4]),
                  "largest_patch_share": np.array([1., .9, .8, .7, .6])}
        share, alive = switch_features.establishment(sample, horizon=2000)
        np.testing.assert_allclose(share, [.9, .9])
        self.assertEqual(alive.tolist(), [False, True])

    def test_done_only_split_paths_and_untrusted_campaigns(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = {"gamma": .03, "alpha": .0125, "p": .3, "track_every": 10_000,
                      "max_forbidden_cycle_length": 6}
            for i, (folder, group, state) in enumerate([
                    ("grid_s1", "grid_s1", "done"), ("grid_s2", "grid_s2", "done"),
                    ("measure", "reference", "running"), ("measure_part2", "p_ladder", "done")]):
                path = root / folder
                path.mkdir()
                job = {"id": group + "/x", "group": group, "base_seed": i, "mode": "fresh",
                       "config": config, "target_timestep": 20_000 if state == "done" else 40_000}
                plan = {"seed_root": 6775, "runs": [job]}
                if folder == "measure_part2":
                    plan["split_from"] = "/server/checkpoints/measure"
                (path / "campaign_plan.json").write_text(json.dumps(plan))
                (path / "campaign_status.json").write_text(json.dumps(
                    {"runs": [{"id": job["id"], "state": state}]}))
                job_path = root / folder.split("_part")[0] / job["id"] / "job_00000_seed_42"
                job_path.mkdir(parents=True)
                (job_path / "analysis.npz").touch()
            record = dict(series([1, 2, 3], [1, 3, 6])["record"], **config,
                          largest_cluster_only=True, populate_first_100=False,
                          lattice_shape=(200, 200), timestep=20_000)
            with patch.object(C.MS, "load_analysis", return_value=record) as read:
                runs, counts = D.server_runs(D.GRID | D.MEASURE, root)
                self.assertEqual(counts, {"complete": 1, "unfinished": 1, "awaiting verified rerun": 2})
                self.assertEqual(runs[0]["group"], "grid_s1")
                self.assertEqual(read.call_count, 1)
                runs, counts = D.server_runs(D.MEASURE, root, offline={"measure"},
                                             verified_redos={"measure_part2"})
                self.assertEqual({r["group"] for r in runs}, {"reference", "p_ladder"})
                self.assertEqual(counts, {"offline partial": 1, "complete": 1})
