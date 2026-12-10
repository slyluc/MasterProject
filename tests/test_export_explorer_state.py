import base64
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import sim_modules as MS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import export_explorer_state as exporter  # noqa: E402


def decode(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows, cols = data["rows"], data["cols"]
    compact = np.frombuffer(base64.b64decode(data["lattice"]), dtype="<i2")
    assert compact.size == rows * cols
    compact = compact.reshape(rows, cols)
    S = len(data["species"])
    bits = np.frombuffer(base64.b64decode(data["gamma_bits"]), dtype=np.uint8)
    assert bits.size == S * ((S + 7) // 8)
    bits = bits.reshape(S, (S + 7) // 8)
    gamma = np.unpackbits(bits, axis=1)[:, :S]
    return data, compact, gamma


def make_run(folder, **overrides):
    settings = dict(L_col=20, L_row=20, D=4, gamma=0.3, alpha=0.05, T=400,
                    track_every=100, seed=3, checkpoint_dir=str(folder),
                    max_forbidden_cycle_length=6)
    settings.update(overrides)
    return MS.SimulationConfig(**settings)


def check_matches(data, compact, gamma, state):
    lattice = state["lattice"]
    species = state["current_species"]
    assert data["format"] == "lattice-explorer/1"
    assert (data["rows"], data["cols"]) == lattice.shape
    assert data["t"] == state["timestep"]
    assert data["species"] == species
    assert data["newest_species"] == state["newest_species"]
    assert data["gamma"] == state["gamma"] and data["alpha"] == state["alpha"]
    assert data["max_forbidden_cycle_length"] == (
        state.get("max_forbidden_cycle_length") or 0
    )
    assert np.array_equal(compact == -1, lattice == -1)
    assert np.array_equal(compact == -2, lattice == 0)
    occupied = lattice > 0
    ids = np.asarray(species)[compact[occupied]]
    assert np.array_equal(ids, lattice[occupied])
    assert np.array_equal(gamma, state["Gamma"].astype(bool).astype(np.uint8))


def test_percolation_export_matches_checkpoint(tmp_path, capsys):
    run = tmp_path / "run"
    make_run(run, p=0.2).run_percolation()
    out = tmp_path / "nested" / "states" / "s.json"
    exporter.main([str(run), "-o", str(out)])
    printed = capsys.readouterr().out
    state = MS.load_checkpoint(run)
    data, compact, gamma = decode(out)
    check_matches(data, compact, gamma, state)
    assert data["p"] == pytest.approx(0.2)
    assert data["largest_cluster_only"] is True
    assert data["effective_p"] == pytest.approx(state["effective_p"])
    assert data["max_forbidden_cycle_length"] == 6
    assert data["max_cycle_rejection_attempts"] == 1_000_000
    assert data["source"]["checkpoint"].startswith("checkpoint_")
    assert data["source"]["timestep"] == state["timestep"]
    assert (compact == -1).any()
    patches = MS.count_patches(state["lattice"])
    assert f"patches {patches}" in printed
    assert f"S {len(state['current_species'])}" in printed
    assert "\n" not in out.read_text(encoding="utf-8").strip()


def test_single_file_and_non_percolation_export(tmp_path):
    run = tmp_path / "run"
    make_run(run, max_forbidden_cycle_length=None).run_main()
    files = sorted(run.glob("checkpoint_*.npz"))
    out = tmp_path / "plain.json"
    exporter.main([str(files[0]), "-o", str(out)])
    state = MS.load_checkpoint(files[0])
    data, compact, gamma = decode(out)
    check_matches(data, compact, gamma, state)
    assert data["p"] is None
    assert data["effective_p"] is None
    assert data["largest_cluster_only"] is None
    assert data["max_forbidden_cycle_length"] == 0
    assert data["source"]["checkpoint"] == files[0].name


def test_timestep_option_prints_note(tmp_path, capsys):
    run = tmp_path / "run"
    make_run(run, p=0.2).run_percolation()
    first = sorted(run.glob("checkpoint_*.npz"))[0]
    step = MS.load_checkpoint(first)["timestep"]
    out = tmp_path / "t.json"
    exporter.main([str(run), "--timestep", str(step), "-o", str(out)])
    assert "13 minutes" in capsys.readouterr().out
    assert decode(out)[0]["t"] == step


def test_too_many_species_is_refused():
    state = {"lattice": np.zeros((2, 2), dtype=np.int64),
             "Gamma": np.zeros((1, 1)), "current_species": list(range(1, 32768)),
             "newest_species": 1, "timestep": 0, "gamma": 0.1, "alpha": 0.1}
    with pytest.raises(ValueError, match="int16"):
        exporter.state_to_json(state, "x.npz")
