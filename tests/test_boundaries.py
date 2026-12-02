import tempfile
import unittest
from pathlib import Path

import numpy as np

import sim_modules as MS


class CountBoundariesTest(unittest.TestCase):
    def test_hand_counted_lattice(self):
        # Species 5 and 7 cannot invade each other (frozen); 9 invades 5 (active).
        # Periodic 2 x 4 lattice; -1 is blocked, 0 empty.
        lattice = np.array([[5, 5, 7, -1],
                            [9, 5, 7, 0]])
        species = [5, 7, 9]
        Gamma = np.zeros((3, 3), dtype=np.uint8)
        Gamma[2, 0] = 1  # 9 -> 5
        frozen, active, contact = MS.count_boundaries(lattice, Gamma, species)
        # Horizontal bonds (wrapping): row 0: 5-5, 5-7 F, 7-x, x-5 -> 1 frozen.
        # row 1: 9-5 A, 5-7 F, 7-0, 0-9 -> 1 active, 1 frozen.
        # Vertical bonds (2 rows wrap, so each column pair counts twice):
        # col 0: 5-9 A twice; col 1: 5-5; col 2: 7-7; col 3: x-0.
        self.assertEqual((frozen, active, contact), (2, 3, 5))

    def test_single_species_has_no_boundary(self):
        lattice = np.full((4, 4), 3)
        self.assertEqual(MS.count_boundaries(lattice, np.zeros((1, 1)), [3]), (0, 0, 0))

    def test_csv_roundtrip_drops_repeats_and_cut_lines(self):
        with tempfile.TemporaryDirectory() as name:
            exported = {"lattice": np.array([[1, 2], [2, 1]]), "Gamma": np.zeros((2, 2)),
                        "current_species": [1, 2]}
            MS._append_boundaries(name, 10, exported)
            MS._append_boundaries(name, 20, exported)
            MS._append_boundaries(name, 20, exported)  # repeated after a restart
            with (Path(name) / MS.BOUNDARY_FILENAME).open("a") as handle:
                handle.write("30,1")  # cut short by a crash
            record = MS.load_boundaries(name)
            np.testing.assert_array_equal(record["timestep"], [10, 20])
            np.testing.assert_array_equal(record["frozen"], [8, 8])
            np.testing.assert_array_equal(record["active"], [0, 0])

    def test_written_by_a_checkpointed_run(self):
        with tempfile.TemporaryDirectory() as name:
            config = MS.SimulationConfig(L_col=20, L_row=20, D=1, gamma=0.3, alpha=0.05,
                                         T=3_000, track_every=1_000, seed=4,
                                         checkpoint_dir=name)
            result = config.run_main()
            record = MS.load_boundaries(name)
            np.testing.assert_array_equal(record["timestep"], [1_000, 2_000, 3_000])
            expected = MS.count_boundaries(result["lattice"], result["Gamma"],
                                           result["current_species"])
            self.assertEqual((record["frozen"][-1], record["active"][-1],
                              record["contact"][-1]), expected)


if __name__ == "__main__":
    unittest.main()
