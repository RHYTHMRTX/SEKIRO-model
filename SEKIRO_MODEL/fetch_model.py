from __future__ import annotations

import argparse
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Iterable

from sekiro_common import load_config


REQUIRED_FILES = ("best.pt", "thresholds.json")
ROOT = Path(__file__).resolve().parent


def _resolve_dir(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def get_run_dirs(config: dict, drive_runs_dir: str | None = None,
                 local_runs_dir: str | None = None) -> tuple[Path, Path]:
    drive = _resolve_dir(drive_runs_dir or config.get("drive_runs_dir", ""))
    local = _resolve_dir(local_runs_dir or config.get("local_runs_dir", "./models"))
    return drive, local


def missing_run_files(run_dir: Path) -> list[str]:
    return [name for name in REQUIRED_FILES if not (run_dir / name).is_file()]


def validate_run_name(run_name: str) -> str:
    if not run_name or run_name in {".", ".."} or Path(run_name).name != run_name:
        raise ValueError(f"Invalid run name: {run_name!r}")
    return run_name


def list_drive_runs(drive_runs_dir: Path) -> list[Path]:
    if not drive_runs_dir.is_dir():
        raise FileNotFoundError(f"Drive runs directory not found: {drive_runs_dir}")
    return sorted(
        (path for path in drive_runs_dir.iterdir() if path.is_dir()),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )


def _require_complete_source(run_dir: Path) -> None:
    missing = missing_run_files(run_dir)
    if missing:
        raise ValueError(f"Run '{run_dir.name}' is incomplete; missing: {', '.join(missing)}")
    for name in REQUIRED_FILES:
        try:
            if (run_dir / name).stat().st_size <= 0:
                raise ValueError(f"Run '{run_dir.name}' has an empty {name}; Drive may still be syncing. Wait and retry.")
        except OSError as exc:
            raise OSError(f"Could not read {run_dir / name}; Drive may still be syncing. Wait and retry.") from exc


def _copy_file_checked(source: Path, destination: Path) -> None:
    try:
        size_before = source.stat().st_size
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        size_after = source.stat().st_size
        copied_size = destination.stat().st_size
    except OSError as exc:
        raise OSError(f"Could not read/copy {source}; Drive may still be syncing. Wait and retry.") from exc
    if size_before != size_after or copied_size != size_after:
        raise OSError(
            f"File size changed during copy for {source.name} "
            f"(before={size_before}, after={size_after}, copied={copied_size}); "
            "Drive may still be syncing. Wait and retry."
        )


def _write_latest(local_runs_dir: Path, run_name: str) -> None:
    local_runs_dir.mkdir(parents=True, exist_ok=True)
    latest = local_runs_dir / "latest.txt"
    temporary = local_runs_dir / f".latest-{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(run_name + "\n", encoding="utf-8")
        os.replace(temporary, latest)
    finally:
        if temporary.exists():
            temporary.unlink()


def copy_run(source: Path, local_runs_dir: Path, force: bool = False) -> Path | None:
    run_name = validate_run_name(source.name)
    _require_complete_source(source)
    destination = local_runs_dir / run_name
    if destination.exists() and not force:
        print(f"SKIP {run_name}: local run already exists (use --force to replace files)")
        return None

    local_runs_dir.mkdir(parents=True, exist_ok=True)
    staging = local_runs_dir / f".{run_name}.fetching-{uuid.uuid4().hex}"
    try:
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            staged_path = staging / relative
            if path.is_dir():
                staged_path.mkdir(parents=True, exist_ok=True)
            elif path.is_file():
                _copy_file_checked(path, staged_path)

        # Check the required pair and every copied file before publishing the run.
        staged_missing = missing_run_files(staging)
        if staged_missing:
            raise OSError(
                f"Staged run '{run_name}' is missing {', '.join(staged_missing)}; "
                "Drive may still be syncing. Wait and retry."
            )
        for path in staging.rglob("*"):
            if path.is_file():
                source_file = source / path.relative_to(staging)
                if source_file.stat().st_size != path.stat().st_size:
                    raise OSError(
                        f"File size mismatch for {source_file.name}; Drive may still be syncing. Wait and retry."
                    )

        destination.mkdir(parents=True, exist_ok=True)
        for path in staging.rglob("*"):
            relative = path.relative_to(staging)
            target = destination / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif path.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, target)

        for path in source.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            source_size = path.stat().st_size
            destination_size = (destination / relative).stat().st_size
            if source_size != destination_size:
                raise OSError(
                    f"Size verification failed for {relative} (source={source_size}, "
                    f"local={destination_size}); Drive may still be syncing. Wait and retry."
                )
        _write_latest(local_runs_dir, run_name)
        print(f"COPIED {run_name} -> {destination}")
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def resolve_local_run(local_runs_dir: Path, run_name: str | None = None) -> tuple[str, Path]:
    if run_name is None:
        latest = local_runs_dir / "latest.txt"
        try:
            run_name = latest.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise FileNotFoundError(
                f"No latest run marker at {latest}. Run fetch_model.py first or pass --run."
            ) from exc
        if not run_name:
            raise ValueError(f"Latest run marker is empty: {latest}")
    run_name = validate_run_name(run_name)
    run_dir = local_runs_dir / run_name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Local model run not found: {run_dir}")
    missing = missing_run_files(run_dir)
    if missing:
        raise FileNotFoundError(f"Local run '{run_name}' is incomplete; missing: {', '.join(missing)}")
    return run_name, run_dir


def print_run_list(drive_runs_dir: Path, local_runs_dir: Path) -> None:
    runs = list_drive_runs(drive_runs_dir)
    if not runs:
        print(f"No run folders found in {drive_runs_dir}")
        return
    print("Drive runs (newest first):")
    print("RUN\tVALIDITY\tLOCAL")
    for run_dir in runs:
        missing = missing_run_files(run_dir)
        validity = "valid" if not missing else "missing " + ", ".join(missing)
        local = "yes" if (local_runs_dir / run_dir.name).is_dir() else "no"
        print(f"{run_dir.name}\t{validity}\t{local}")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy a completed training run from synced Drive")
    parser.add_argument("--config", default=None)
    parser.add_argument("--drive-runs-dir", default=None)
    parser.add_argument("--local-runs-dir", default=None)
    parser.add_argument("--run", default=None)
    parser.add_argument("--list", action="store_true", dest="list_runs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        drive_runs_dir, local_runs_dir = get_run_dirs(
            config, args.drive_runs_dir, args.local_runs_dir
        )
        if args.list_runs:
            print_run_list(drive_runs_dir, local_runs_dir)
            return 0
        if not drive_runs_dir.is_dir():
            raise FileNotFoundError(f"Drive runs directory not found: {drive_runs_dir}")
        if args.run is None:
            runs = list_drive_runs(drive_runs_dir)
            if not runs:
                raise FileNotFoundError(f"No run folders found in {drive_runs_dir}")
            source = runs[0]
        else:
            source = drive_runs_dir / validate_run_name(args.run)
            if not source.is_dir():
                raise FileNotFoundError(f"Drive run not found: {source}")
        copy_run(source, local_runs_dir, force=args.force)
        return 0
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
