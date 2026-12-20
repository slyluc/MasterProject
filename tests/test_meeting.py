"""Exercise the same ZIP and offline checks used by the December download."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from analysis import meeting
from tools import meeting_results as transfer
import sim_modules as MS


class MeetingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.origin = transfer.CAMPAIGNS[1]
        self.name = self.origin + "_part2"
        self.job = dict(id="grid_s2/sample", group="grid_s2", base_seed=12, mode="fresh",
                        target_timestep=100_000_000, folder=f"/scratch/{self.origin}/grid_s2/sample",
                        config=dict(p=.30, gamma=.03, alpha=.0125, max_forbidden_cycle_length=6,
                                    track_every=10_000))
        split = self.source / self.name
        split.mkdir(parents=True)
        (split / "campaign_plan.json").write_text(json.dumps(
            dict(seed_root=6774, split_from="/scratch/"+self.origin, runs=[self.job])))
        (split / "campaign_status.json").write_text(json.dumps(
            dict(updated="2026-12-20", runs=[dict(id=self.job["id"], state="running")])))
        self.base = self.source / self.origin / self.job["id"]
        self.folder = self.base / "job_00000_seed_21"
        self.folder.mkdir(parents=True)
        (self.base / "batch_plan.json").write_text(json.dumps(dict(base_seed=12, jobs=[dict(seed=21)])))
        np.savez(self.folder / "analysis.npz", format_version=MS._ANALYSIS_VERSION,
                 timestep=20_000, target_timestep=100_000_000, tracked_timesteps=[0, 10000, 20000],
                 diversity_history=[1, 2, 2], patch_history=[1, 2, 3], lattice_shape=[200, 200],
                 largest_cluster_only=True, populate_first_100=False, initial_newest_species=1,
                 **self.job["config"])
        for t in (10_000, 20_000):
            np.savez(self.folder / f"checkpoint_{t:012d}.npz", timestep=t, Gamma=np.zeros((2, 2)))

    def collect(self):
        dest = self.root / "copy"
        data = io.BytesIO()
        transfer.snapshot(self.source, data)
        transfer.unpack(data, dest)
        manifest = json.loads((dest / "snapshot.json").read_bytes())
        for info in manifest["runs"].values():
            info["batch_time"] = meeting.FIX + 1
        return dest, manifest

    def test_split_partial_and_compact_network(self):
        dest, manifest = self.collect()
        self.assertEqual(len(list(dest.rglob("*.Gamma.npy"))), 1)
        self.assertEqual(len(list(dest.rglob("checkpoint_*.npz"))), 1)
        records, checks = meeting.audit(dest, manifest)
        self.assertEqual(len(records), 1, checks)
        self.assertEqual(checks[0]["end_M"], .02)
        self.assertEqual(checks[0]["networks"], 2)
        next(iter(manifest["runs"].values()))["batch_time"] = meeting.FIX - 1
        self.assertFalse(meeting.audit(dest, manifest)[0])

    def test_rejects_forbidden_cycle_in_older_network(self):
        np.savez(self.folder / "checkpoint_000000010000.npz", timestep=10_000, Gamma=np.ones((2, 2)))
        records, checks = meeting.audit(*self.collect())
        self.assertFalse(records)
        self.assertIn("forbidden short cycle", checks[0]["reason"])

    def test_interrupted_write_requires_matching_prefix(self):
        np.savez(self.folder / "checkpoint_000000030000.npz", timestep=30_000,
                 Gamma=np.zeros((2, 2)), tracked_timesteps=[0, 10000, 20000, 30000],
                 diversity_history=[1, 2, 2, 3], patch_history=[1, 2, 3, -1])
        dest, manifest = self.collect()
        records, checks = meeting.audit(dest, manifest)
        self.assertTrue(checks[0]["newer_lattice"])
        self.assertEqual(records[0]["record"]["timestep"], 20_000)
        latest = next(dest.rglob("checkpoint_000000030000.npz"))
        with np.load(latest) as saved:
            broken = dict(saved)
        broken["patch_history"][1] = 9
        np.savez(latest, **broken)
        records, checks = meeting.audit(dest, manifest)
        self.assertFalse(records)
        self.assertIn("prefix disagree", checks[0]["reason"])

    def test_does_not_extract_parent_directory(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("snapshot.json", "{}")
            archive.writestr("../outside", "bad")
        with self.assertRaises(ValueError):
            transfer.unpack(stream, self.root / "copy")
        self.assertFalse((self.root / "outside").exists())

    def test_fetch_replay_updates_only_the_replay(self):
        replay, dest = self.root / "server", self.root / "local"
        (replay / "results").mkdir(parents=True)
        (replay / "plan.json").write_text(json.dumps(dict(starts=[{}], replicas=2)))
        dest.mkdir()
        (dest / "snapshot.json").write_bytes(b"original")
        for i in range(2):
            name = f"{i:07d}.npz"
            (replay / "results" / name).write_bytes(b"published")
            if i:
                (replay / "extra").mkdir()
                (replay / "extra/0000002.npz").write_bytes(b"additional")
                (replay / "extra/0000003.tmp").touch()
            stage = self.root / f"stage{i}"
            data = io.BytesIO()
            transfer.snapshot(self.source, data, replay=replay, replay_only=True)
            transfer.unpack(data, stage)
            transfer.add_replay(stage, dest)
            self.assertEqual((dest / "campaign/results" / name).read_bytes(), b"published")
            self.assertEqual((dest / "snapshot.json").read_bytes(), b"original")
            self.assertFalse((dest / self.name).exists())
        self.assertEqual((dest / "campaign/extra/0000002.npz").read_bytes(), b"additional")
        self.assertFalse((dest / "campaign/extra/0000003.tmp").exists())
