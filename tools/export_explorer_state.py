"""Turn a simulation checkpoint into a JSON state for the Lattice explorer.

    python tools/export_explorer_state.py <checkpoint.npz | folder> \
        [--timestep T] -o explorer/states/name.json

A folder without ``--timestep`` uses its newest checkpoint. With
``--timestep`` the snapshot is loaded, or rebuilt by replay when pruning
removed it (``MS.recreate_checkpoint``), which can take up to about 13
minutes. The JSON follows the "lattice-explorer/1" format read by
``explorer/lattice_explorer.html``. The random state is not exported.
"""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import sim_modules as MS  # noqa: E402

FORMAT = "lattice-explorer/1"
BLOCKED = -1
EMPTY = -2
MAX_SPECIES = 32766  # int16 indices must stay below the -1 / -2 sentinels' range
DEFAULT_REJECTION_ATTEMPTS = 1_000_000


def _b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _optional(state, key, cast):
    value = state.get(key)
    return None if value is None else cast(value)


def state_to_json(state, source_name):
    """Return the explorer JSON dictionary for a loaded checkpoint state."""
    lattice = np.asarray(state["lattice"])
    if lattice.ndim != 2:
        raise ValueError("checkpoint lattice must be two-dimensional")
    species = [int(s) for s in state["current_species"]]
    S = len(species)
    if S >= 32767:
        raise ValueError(
            f"{S} species do not fit the explorer's int16 lattice (limit 32766)"
        )
    gamma = np.asarray(state["Gamma"])
    if gamma.shape != (S, S):
        raise ValueError(f"Gamma is {gamma.shape} but the checkpoint has {S} species")
    index_of = {sid: i for i, sid in enumerate(species)}
    if len(index_of) != S:
        raise ValueError("current_species contains duplicate ids")

    compact = np.full(lattice.shape, EMPTY, dtype=np.int16)
    compact[lattice == 0] = EMPTY
    compact[lattice < 0] = BLOCKED
    occupied = lattice > 0
    if species:
        ids = np.asarray(species, dtype=np.int64)
        order = np.argsort(ids)
        pos = np.searchsorted(ids[order], lattice[occupied])
        pos = np.minimum(pos, S - 1)
        found = ids[order][pos] == lattice[occupied]
        if not found.all():
            missing = np.unique(lattice[occupied][~found])[:5].tolist()
            raise ValueError(f"lattice holds ids not in current_species: {missing}")
        compact[occupied] = order[pos].astype(np.int16)
    elif occupied.any():
        raise ValueError("lattice holds species but current_species is empty")

    cycle = state.get("max_forbidden_cycle_length")
    return {
        "format": FORMAT,
        "rows": int(lattice.shape[0]),
        "cols": int(lattice.shape[1]),
        "t": int(state["timestep"]),
        "gamma": float(state["gamma"]),
        "alpha": float(state["alpha"]),
        "p": _optional(state, "p", float),
        "effective_p": _optional(state, "effective_p", float),
        "largest_cluster_only": _optional(state, "largest_cluster_only", bool),
        "max_forbidden_cycle_length": int(cycle or 0),
        "max_cycle_rejection_attempts": int(
            state.get("max_cycle_rejection_attempts", DEFAULT_REJECTION_ATTEMPTS)
        ),
        "species": species,
        "newest_species": int(state["newest_species"]),
        "lattice": _b64(compact.astype("<i2")),
        "gamma_bits": _b64(np.packbits(gamma.astype(bool), axis=1)),
        "source": {"checkpoint": source_name, "timestep": int(state["timestep"])},
    }


def export(source, output, timestep=None, log=print):
    """Load a checkpoint, write the JSON, and return the loaded state."""
    source = Path(source).expanduser()
    if timestep is None:
        state = MS.load_checkpoint(source)
    else:
        log("Rebuilding a pruned snapshot can take up to about 13 minutes.")
        state = MS.recreate_checkpoint(source, timestep)
    name = Path(state.get("checkpoint_path", source)).name
    if timestep is not None and not name.startswith("checkpoint_"):
        name = f"checkpoint_{int(timestep):012d}.npz"
    payload = state_to_json(state, name)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    lattice = state["lattice"]
    log(f"Wrote {output} ({output.stat().st_size:,} bytes)")
    log(f"shape {lattice.shape[0]}x{lattice.shape[1]}, t {payload['t']}, "
        f"S {len(payload['species'])}, patches {MS.count_patches(lattice)}")
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="checkpoint .npz file, or a checkpoint folder")
    parser.add_argument("--timestep", type=int, default=None,
                        help="rebuild this timestep from the folder (slow if pruned)")
    parser.add_argument("-o", "--output", required=True, help="JSON file to write")
    args = parser.parse_args(argv)
    export(args.source, args.output, args.timestep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
