"""Checks on the portable analysis and its independent baseline."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis import measure_model as M, results


class ResultsTests(unittest.TestCase):
    def test_bundled_folders_before_drive_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, {}, clear=True):
            root = Path(name)
            with patch.object(results, "PROJECT", root):
                folder = root / "data" / results.SNAPSHOT
                previous = root / "data/dec17/measure_20261202"
                folder.mkdir(parents=True)
                previous.mkdir(parents=True)
                self.assertEqual(results.meeting_dir(), folder)
                self.assertEqual(results.baseline_dir(), previous)
                os.environ["MEETING_DIR"] = str(root)
                self.assertEqual(results.meeting_dir(), root.resolve())

    def test_frozen_calibration_and_current_fit_are_distinct(self):
        self.assertAlmostEqual(M.coefficients(path=M.DEC17)[0, 0], .035, places=3)
        self.assertFalse(np.array_equal(M.coefficients(path=M.DEC17), M.coefficients()))

    def test_extra_tasks_and_audit_must_match(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for sub in ("results", "report", "extra"):
                (folder / sub).mkdir()
            (folder / "plan.json").write_text(json.dumps(dict(
                replicas=1, mode="both", starts=[dict(seed=7, t=3)])))
            (folder / "results/0000000.npz").touch()
            audit = folder / "report/audit.csv"
            header = "task,seed,t,replica,episodes,sweeps,censored,replayed\n"
            original = "0,7,3,0,1,2,0,1\n"
            audit.write_text(header + original)
            (folder / "report/errors.csv").write_text("")
            (folder / "report/curves.csv").write_text("episodes,sweeps\n1,2\n")
            self.assertEqual(results.replay_tables(folder)[0]["replayed"], 1)
            (folder / "extra/0000001.npz").touch()
            with self.assertRaisesRegex(ValueError, "Task list changed"):
                results.replay_tables(folder)
            audit.write_text(header + original + "1,7,3,1,0,0,1,0\n")
            self.assertEqual(results.replay_tables(folder)[0]["extra"], 1)
            audit.write_text(header + original + "1,7,3,1,0,0,1,1\n")
            with self.assertRaisesRegex(ValueError, "source plan"):
                results.replay_tables(folder)

    def test_prey_power_is_applied_after_weighted_pooling(self):
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)
            (p / "prey.csv").write_text(
                "p,gamma,arm,role,k,sweeps,q,r\n"
                "0.3,0.03,single,root,2,10,1,0.3\n"
                "0.3,0.03,single,root,2,30,0.5,0.1\n"
                "0.3,0.03,batch,root,2,200,0.3,0.3\n")
            n, proxy, r = results.prey_comparison(p)["root", 2]
            self.assertEqual(n, 40)
            self.assertAlmostEqual(proxy, .625**2)
            self.assertAlmostEqual(r, .15)
