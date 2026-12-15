from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from reward_detector import PerilousDetector
from sekiro_common import (SekiroDataset, SmallCNN, active_outputs, load_config,
                           filter_excluded_sessions, list_sessions, pos_weight_from_targets)


def allocate_run_dir(runs_dir: str | Path) -> Path:
    runs_dir = Path(runs_dir).expanduser()
    runs_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(r"run_(\d+)$")
    numbers = [
        int(match.group(1))
        for path in runs_dir.iterdir()
        if path.is_dir() and (match := pattern.fullmatch(path.name))
    ]
    number = max(numbers, default=0) + 1
    while True:
        run_dir = runs_dir / f"run_{number:03d}"
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            number += 1


def write_run_info(path: Path, information: dict) -> None:
    path.write_text(json.dumps(information, indent=2), encoding="utf-8")


def session_split(sessions: list[Path], seed: int, val_fraction: float = 0.2) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    names = [p.as_posix() for p in sessions]
    rng.shuffle(names)
    val_count = max(1, round(len(names) * val_fraction)) if len(names) > 1 else 0
    val = names[:val_count]
    train = names[val_count:]
    assert set(train).isdisjoint(val)
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", nargs="+", default=["data_sekiro"])
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--output-dir", default=None,
                        help="Deprecated alias for the runs directory")
    parser.add_argument("--config", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--frame-stride", type=int, default=None,
                        help="Override the frame spacing used by frame stacking")
    args = parser.parse_args()
    config = load_config(args.config)
    training = config["training"]
    training.setdefault("perilous_weight", 3.0)
    if args.frame_stride is not None:
        if args.frame_stride < 1:
            raise ValueError("--frame-stride must be at least 1")
        training["frame_stride"] = args.frame_stride
    random.seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    torch.manual_seed(int(training["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(training["seed"]))
    names = active_outputs(config)
    print(f"Active outputs ({len(names)}): {names}")
    if len(names) != 10 or "sakura_dance" not in names:
        raise RuntimeError("Expected exactly 10 active outputs, including sakura_dance")

    sessions = filter_excluded_sessions(list_sessions(args.data_dir), config)
    if not sessions:
        excluded = config.get("exclude_sessions", [])
        raise FileNotFoundError(
            f"No eligible session folders found in {args.data_dir}; "
            f"excluded_sessions={excluded}"
        )
    seed = int(training["seed"])
    train_names, val_names = session_split(sessions, seed, args.val_fraction)
    print(f"Train sessions ({len(train_names)}): {train_names}")
    print(f"Val sessions ({len(val_names)}): {val_names}")

    perilous_detector = PerilousDetector(config.get("perilous", {}))
    train_set = SekiroDataset(
        args.data_dir, config, train_names, train=True,
        cue_detector=perilous_detector.detect_perilous,
        perilous_weight=float(training["perilous_weight"]), return_weights=True,
    )
    val_set = SekiroDataset(
        args.data_dir, config, val_names, train=False,
        cue_detector=perilous_detector.detect_perilous,
        perilous_weight=float(training["perilous_weight"]), return_weights=True,
    )
    train_loader = DataLoader(train_set, batch_size=int(training["batch_size"]), shuffle=True,
                              num_workers=int(training["num_workers"]))
    val_loader = DataLoader(val_set, batch_size=int(training["batch_size"]), shuffle=False,
                            num_workers=int(training["num_workers"]))
    all_targets = np.stack([train_set[index][1].numpy() for index in range(len(train_set))]) if len(train_set) else np.empty((0, len(names)))
    pos_weight = pos_weight_from_targets(all_targets)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(len(names), int(training["frame_stack"]), bool(training["use_prev_action"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training["learning_rate"]))
    best_loss = float("inf")
    start_epoch = 0
    scaler = torch.amp.GradScaler("cuda", enabled=bool(training["mixed_precision"] and device.type == "cuda"))
    runs_root = Path(args.runs_dir or args.output_dir or training["runs_dir"]).expanduser()
    if args.resume:
        resume_path = Path(args.resume).expanduser()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        candidate_run = resume_path.parent
        output_dir = candidate_run if re.fullmatch(r"run_\d+", candidate_run.name) else allocate_run_dir(runs_root)
        checkpoint = torch.load(args.resume, map_location=device)
        if checkpoint.get("active_outputs") != names:
            raise ValueError(
                "Resume checkpoint output labels do not match the current project. "
                "Start a new run to train sakura_dance."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_loss = float(checkpoint.get("best_loss", best_loss))
    else:
        output_dir = allocate_run_dir(runs_root)
    run_info_path = output_dir / "run_info.json"
    run_info = {
        "run_name": output_dir.name,
        "data_batches_used": [str(Path(directory).expanduser().resolve()) for directory in args.data_dir],
        "train_sessions": train_names,
        "validation_sessions": val_names,
        "config": config,
        "seed": seed,
        "per_output_f1": {},
        "best_checkpoint": "best.pt",
        "last_checkpoint": "last.pt",
    }
    if run_info_path.is_file():
        existing_info = json.loads(run_info_path.read_text(encoding="utf-8"))
        existing_info.update(run_info)
        run_info = existing_info
    write_run_info(run_info_path, run_info)
    print(f"Run output: {output_dir}")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device), reduction="none")
    epochs = args.epochs or int(training["epochs"])
    patience = int(training["patience"])
    stale = 0

    def evaluate(loader):
        model.eval()
        losses = []
        with torch.no_grad():
            for frames, targets, sample_weights in loader:
                frames, targets = frames.to(device), targets.to(device)
                sample_weights = sample_weights.to(device)
                previous = targets.new_zeros(targets.shape) if training["use_prev_action"] else None
                logits = model(frames, previous)
                per_frame_loss = loss_fn(logits, targets).mean(dim=1)
                losses.append((per_frame_loss * sample_weights).mean().item())
        return float(np.mean(losses)) if losses else float("inf")

    for epoch in range(start_epoch, epochs):
        model.train()
        for frames, targets, sample_weights in train_loader:
            frames, targets = frames.to(device), targets.to(device)
            sample_weights = sample_weights.to(device)
            previous = targets.new_zeros(targets.shape) if training["use_prev_action"] else None
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=bool(training["mixed_precision"] and device.type == "cuda")):
                per_frame_loss = loss_fn(model(frames, previous), targets).mean(dim=1)
                loss = (per_frame_loss * sample_weights).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        val_loss = evaluate(val_loader)
        checkpoint = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
            "best_loss": best_loss, "split": {"train": train_names, "val": val_names},
            "seed": seed, "config": config, "active_outputs": names,
            "frame_stack": int(training["frame_stack"]),
            "use_prev_action": bool(training["use_prev_action"]),
            "run_dir": str(output_dir.resolve()),
            "data_dirs": [str(Path(directory).expanduser().resolve()) for directory in args.data_dir],
        }
        torch.save(checkpoint, output_dir / "last.pt")
        print(f"Epoch {epoch + 1}/{epochs} | val_loss={val_loss:.6f} | seed={seed}")
        if val_loss < best_loss:
            best_loss = val_loss
            stale = 0
            checkpoint["best_loss"] = best_loss
            torch.save(checkpoint, output_dir / "best.pt")
        else:
            stale += 1
            if stale >= patience:
                print("Early stopping.")
                break
    run_info["completed_epochs"] = epoch + 1 if epochs > start_epoch else start_epoch
    run_info["best_validation_loss"] = best_loss
    write_run_info(run_info_path, run_info)


if __name__ == "__main__":
    main()
