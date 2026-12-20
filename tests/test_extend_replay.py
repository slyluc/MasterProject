"""Timed extensions retain the original starts, archive windows and parent groups."""
from concurrent.futures import Future
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis import relay_events as E, relay_model as R
from tools import extend_replay as extra


def settings():
    return dict(seed=6776, replicas=2, starts=[
        dict(p=p, gamma=.03, seed=10*setting+parent, t=t)
        for setting, p in enumerate((.15, .30)) for parent in range(3) for t in (10, 20)])


class ExtensionTests(unittest.TestCase):
    def test_rounds_balance_settings_and_parents_and_resume_gaps(self):
        plan = settings()
        first = list(islice(extra.pending(plan, set()), 24))
        self.assertEqual(set(first), set(range(24, 48)))
        records = [plan["starts"][i % 12] for i in first]
        self.assertEqual(len({r["seed"] for r in records[:6]}), 6)
        for i in range(0, 24, 2):
            self.assertNotEqual(records[i]["p"], records[i+1]["p"])
        done = set(first[:10]) - {first[2]}
        resumed = list(islice(extra.pending(plan, done), 15))
        self.assertEqual(resumed, [first[2]] + first[10:])

    def test_deadline_drains_started_tasks_and_stops_submitting(self):
        clock = [0]
        submitted = []

        class Pool:
            def submit(self, func, task):
                submitted.append(task)
                clock[0] += 1
                future = Future()
                future.set_result((5, 1))
                return future

        with patch.object(extra.time, "monotonic", side_effect=lambda: clock[0]):
            self.assertEqual(extra.dispatch(Pool(), iter(range(50)), 2, 3), (3, 15, 3))
            self.assertEqual(submitted, [0, 1, 2])
            self.assertEqual(extra.dispatch(Pool(), iter(range(50)), 2, 3), (0, 0, 0))
            self.assertEqual(extra.dispatch(Pool(), iter(range(50)), 2, 100, limit=1), (1, 5, 1))

    def test_extra_mapping_and_duplicate_archive_rejection(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            raw = json.dumps(settings()).encode()
            (path / "plan.json").write_bytes(raw)
            (path / "extra").mkdir()
            (path / "results").mkdir()
            fields = dict(plan=sha256(raw).hexdigest(), episodes=np.empty(0, E.EPISODE_DTYPE),
                          sweeps=np.empty((0, len(E.FIELDS)), int), censored=np.empty(0, E.CENSOR_DTYPE))
            np.savez(path / "results/0000000.npz", task=0, archive='{"arrivals": 2}', **fields)
            target = path / "extra/0000027.npz"
            np.savez(target, task=27, start=3, replica=2, archive="{}", **fields)
            (path / "extra/0000028.tmp").touch()
            _, audits, *_ = R.collect(path, partial=True)
            self.assertEqual([(r["seed"], r["t"], r["replica"], r["replayed"]) for r in audits],
                             [(0, 10, 0, 1), (1, 20, 2, 0)])
            for start, archive in [(3, '{"arrivals": 2}'), (4, "{}")]:
                np.savez(target, task=27, start=start, replica=2, archive=archive, **fields)
                with self.assertRaisesRegex(ValueError, "Unexpected extension"):
                    R.collect(path, partial=True)
            target.rename(path / "extra/0000000.npz")
            with self.assertRaisesRegex(ValueError, "Unexpected extension task"):
                R.collect(path, partial=True)
