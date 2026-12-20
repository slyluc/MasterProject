"""Download December campaign data over SSH and build the local meeting report.

The remote process uses only Python 3.9+ and writes the ZIP to the SSH stream.
It never changes the server files. Run this script on Windows, from the project.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path, PureWindowsPath
import shlex
import subprocess
import sys
import tempfile
import zipfile


CAMPAIGNS = ("grid_s1_20261202", "grid_s2_20261202", "grid_s2_20261202_part2",
             "measure_20261202", "measure_20261202_part2")
SCRATCH = Path("/nbi/user-scratch/j/jqs943")
PROJECT = Path(__file__).resolve().parents[1] if __file__ != "<stdin>" else None


def say(*args):
    print(*args, file=sys.stderr, flush=True)


def find_replay(explicit, root):
    if explicit:
        path = Path(explicit).expanduser()
        if not (path / "plan.json").is_file():
            raise FileNotFoundError(f"No replay plan under {path}")
        return path
    candidates = [p / "replay_server/campaign" for p in
                  (root.parent, Path.home(), Path.home() / "MasterProject", root.parent / "MasterProject")]
    candidates.extend([root / "replay_20261218", root / "replay_server/campaign"])
    for path in candidates:
        if (path / "plan.json").is_file() and any((path / "results").glob("[0-9]*.npz")):
            return path
    return None


def snapshot(root, stream, replay=None, all_snapshots=False, replay_only=False):
    """Use active plan IDs only. Split jobs still live under the original tree."""
    root = Path(root).expanduser().resolve()
    info = {"root": str(root), "started": datetime.now().astimezone().isoformat(),
            "all_snapshots": all_snapshots, "runs": {}, "replay": None}
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as out:
        def save(path):
            path.resolve().relative_to(root)
            if path.is_file():
                out.write(path, path.relative_to(root).as_posix())

        for name in (() if replay_only else CAMPAIGNS):
            folder = root / name
            plan_path = folder / "campaign_plan.json"
            if not plan_path.is_file():
                say("Missing plan:", plan_path)
                continue
            plan = json.loads(plan_path.read_bytes())
            origin = PureWindowsPath(plan.get("split_from", name)).name
            if origin != name.removesuffix("_part2"):
                raise ValueError(f"Unexpected split in {plan_path}")
            for file in ("campaign_plan.json", "campaign_status.json", "campaign.log"):
                save(folder / file)
            say(name, "-", len(plan["runs"]), "planned runs")
            for index, job in enumerate(plan["runs"], 1):
                base = root / origin / job["id"]
                base.resolve().relative_to(root / origin)
                if "folder" in job and not PureWindowsPath(job["folder"]).as_posix().endswith(
                        "/" + origin + "/" + job["id"]):
                    raise ValueError(f"Split folder mismatch at {base}")
                key = base.relative_to(root).as_posix()
                if key in info["runs"]:
                    raise ValueError(f"Repeated active job {key}")
                row = info["runs"][key] = {"campaign": name, "networks": 0}
                batch = base / "batch_plan.json"
                save(batch)
                if batch.exists():
                    row["batch_time"] = batch.stat().st_mtime
                for directory in base.glob("job_*"):
                    directory.resolve().relative_to(root / origin)
                    record = directory / "analysis.npz"
                    before = record.stat().st_mtime_ns if record.exists() else None
                    save(record)
                    save(directory / "boundaries.csv")
                    states = sorted(path for path in directory.glob("checkpoint_*.npz")
                                    if path.stem[11:].isdigit())
                    keep = set(states[-1:])
                    if job["group"] == "reference":
                        keep.update([s for s in states if int(s.stem[11:]) % 1_000_000 == 0][-21:])
                    for path in states:
                        path.resolve().relative_to(root)
                        if all_snapshots or path in keep:
                            save(path)
                        else:
                            # Only the interaction matrix is needed for the cycle audit.
                            with zipfile.ZipFile(path) as archive:
                                out.writestr(path.relative_to(root).with_suffix(".Gamma.npy").as_posix(),
                                             archive.read("Gamma.npy"))
                        row["networks"] += 1
                        if path.stat().st_mtime < row.get("batch_time", 0):
                            row["predates_batch"] = True
                    if before != (record.stat().st_mtime_ns if record.exists() else None):
                        row["changed"] = True
                if index % 20 == 0:
                    say("  copied", index, "of", len(plan["runs"]))
        if not replay_only and not info["runs"]:
            raise FileNotFoundError(f"No December campaigns found under {root}")
        path = find_replay(replay, root)
        if path:
            plan = json.loads((path / "plan.json").read_bytes())
            expected = len(plan["starts"]) * plan["replicas"]
            out.write(path / "plan.json", "campaign/plan.json")
            n = 0
            for i in range(expected):
                file = path / "results" / f"{i:07d}.npz"
                if file.is_file():
                    out.write(file, "campaign/results/" + file.name)
                    n += 1
            say("Replay:", n, "of", expected, "tasks from", path)
            extra = sorted((path / "extra").glob("[0-9]*.npz"))
            for file in extra:
                if int(file.stem) < expected or file.name != f"{int(file.stem):07d}.npz":
                    raise ValueError(f"Unexpected extension task {file}")
                out.write(file, "campaign/extra/" + file.name)
            if extra:
                say("Extra quasistatic tasks:", len(extra))
            if replay_only and not n:
                raise ValueError("No published replay tasks yet.")
            info["replay"] = str(path)
        elif replay_only:
            raise FileNotFoundError("No published replay. Check the path with --replay.")
        else:
            say("No published replay found in standard locations.")
        out.writestr("snapshot.json", json.dumps(info, indent=2))


def unpack(archive, dest):
    with zipfile.ZipFile(archive) as source:
        for name in source.namelist():
            parts = PureWindowsPath(name)
            if parts.anchor or ".." in parts.parts or ":" in name or "\\" in name:
                raise ValueError(f"Invalid ZIP entry {name}")
            (dest / name).resolve().relative_to(dest.resolve())
        source.getinfo("snapshot.json")
        source.extractall(dest)  # checks each file's CRC as it is read


def transfer(args, dest):
    remote = ["python3", "-", "--stream"]
    if args.fetch_replay:
        remote.append("--replay-only")
    if args.root:
        remote += ["--root", args.root]
    if args.replay:
        remote += ["--replay", args.replay]
    if args.all_snapshots:
        remote.append("--all-snapshots")
    archive = dest / "transfer.zip.part"
    with archive.open("xb") as handle:
        subprocess.run(["ssh", "-T", "-o", "ServerAliveInterval=30", args.host, shlex.join(remote)],
                       input=Path(__file__).read_bytes(), stdout=handle, check=True)
    say("Extracting and checking", round(archive.stat().st_size / 1e6), "MB")
    unpack(archive, dest)
    archive.unlink()


def add_replay(stage, dest):
    """Keep the original export and never replace published results."""
    incoming, existing = stage / "campaign", dest / "campaign"
    if not existing.exists():
        incoming.rename(existing)
        return
    if (existing / "plan.json").read_bytes() != (incoming / "plan.json").read_bytes():
        raise ValueError("The downloaded replay plan differs from the local plan.")
    for group in ("results", "extra"):
        if not (incoming / group).exists():
            continue
        (existing / group).mkdir(exist_ok=True)
        for file in (incoming / group).glob("*.npz"):
            target = existing / group / file.name
            if not target.exists():
                file.rename(target)


def download(args):
    if args.fetch_replay:
        dest = args.fetch_replay.resolve()
        if not (dest / "snapshot.json").is_file():
            raise FileNotFoundError("Supply the local meeting folder containing snapshot.json")
        with tempfile.TemporaryDirectory(dir=dest) as folder:
            stage = Path(folder)
            transfer(args, stage)
            add_replay(stage, dest)
        return dest
    dest = args.output / datetime.now().strftime("meeting_%Y%m%d_%H%M%S")
    dest.mkdir(parents=True, exist_ok=False)
    say("New download:", dest)
    transfer(args, dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="cell1")
    parser.add_argument("--root", help="Server checkpoints directory (defaults to OUT or scratch)")
    parser.add_argument("--replay", help="Full server campaign path containing replay plan.json")
    parser.add_argument("--output", type=Path, default=Path("D:/MasterProject"))
    parser.add_argument("--all-snapshots", action="store_true", help="Include every lattice as well")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", type=Path, help="Reuse a previously downloaded directory")
    mode.add_argument("--fetch-replay", type=Path, metavar="FOLDER",
                      help="Add replay outputs to a local meeting folder and refresh the report")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--stream", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--replay-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stream:
        snapshot(args.root or os.environ.get("OUT") or SCRATCH / "checkpoints",
                 sys.stdout.buffer, args.replay, args.all_snapshots, args.replay_only)
        return
    dest = (args.offline or download(args)).resolve()
    say("Local data:", dest)
    if not args.download_only:
        subprocess.run([sys.executable, "-X", "utf8", "-m", "analysis.meeting", str(dest)],
                       cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
