import unittest

import sim_modules as MS


class KernelSingleVersionTest(unittest.TestCase):
    """Runs with and without a cycle limit must share one compiled kernel.

    With two versions, numba's on-disk cache could hand a run the other rule's code when many
    processes compiled at once (December 2026, cell2): runs with a limit then ran without
    rejection. See sim_modules._simulate_lattice.
    """

    def test_one_compiled_version_for_every_cycle_rule(self):
        for limit in (None, 6, 4):
            config = MS.SimulationConfig(L_col=12, L_row=12, D=1, gamma=0.2, alpha=0.2, T=600,
                                         track_every=100, seed=3,
                                         max_forbidden_cycle_length=limit)
            config.run_main()
        signatures = MS._run_compiled_simulation.signatures
        self.assertEqual(len(signatures), 1, signatures)

    def test_limit_is_applied(self):
        config = MS.SimulationConfig(L_col=20, L_row=20, D=1, gamma=0.25, alpha=0.3, T=20_000,
                                     track_every=1_000, seed=5, max_forbidden_cycle_length=4,
                                     max_cycle_rejection_attempts=10_000_000)
        result = config.run_main()
        self.assertGreater(len(result["current_species"]), 3)
        self.assertFalse(MS._has_forbidden_directed_cycle(result["Gamma"], 4))


if __name__ == "__main__":
    unittest.main()
