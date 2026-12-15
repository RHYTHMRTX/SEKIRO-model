from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

from reward_detector import PerilousDetector, perilous_window_mask
from sekiro_common import (
    SekiroDataset,
    SmallCNN,
    active_outputs,
    filter_excluded_sessions,
    load_config,
)
from sekiro_common import load_session


def optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = y_score >= threshold
        tp = np.sum(predicted & y_true)
        fp = np.sum(predicted & ~y_true)
        fn = np.sum(~predicted & y_true)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_f1, best_threshold = f1, float(threshold)
    return best_threshold, best_f1


def write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None,
                        help="Optional path; must be thresholds.json beside the checkpoint")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    run_dir = checkpoint_path.parent
    thresholds_path = run_dir / "thresholds.json"
    if args.output is not None and Path(args.output).expanduser().resolve() != thresholds_path:
        raise ValueError("thresholds.json must be written beside the checkpoint being evaluated")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", load_config())
    runtime_config = load_config(args.config)
    config["exclude_sessions"] = runtime_config.get("exclude_sessions", [])
    names = active_outputs(config)
    checkpoint_names = checkpoint.get("active_outputs", names)
    if checkpoint_names != names:
        raise ValueError(
            "Checkpoint active outputs do not match the current project labels. "
            "Retrain with sakura_dance before evaluating this checkpoint."
        )
    print(f"Active outputs ({len(names)}): {names}")
    if "split" not in checkpoint:
        print("WARNING: checkpoint has no saved split; refusing to silently infer evaluation data.")
        return
    split = checkpoint["split"]
    val_sessions = filter_excluded_sessions(
        [Path(session_path) for session_path in split["val"]], config
    )
    val_names = [path.as_posix() for path in val_sessions]
    if not val_names:
        raise RuntimeError(
            "All saved validation sessions are excluded by exclude_sessions; "
            "select a different evaluation split."
        )
    seed = args.seed if args.seed is not None else checkpoint.get("seed")
    print(f"Using saved split and seed={seed}")
    data_dirs = checkpoint.get("data_dirs")
    if not data_dirs:
        data_dirs = [str(Path(p).parent) for p in split["val"]]
    unique_dirs = list(dict.fromkeys(data_dirs))
    dataset = SekiroDataset(unique_dirs, config, val_names, train=False)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    model = SmallCNN(
        len(names),
        int(checkpoint.get("frame_stack", config["training"]["frame_stack"])),
        bool(checkpoint.get("use_prev_action", False)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    targets = []
    scores = []
    with torch.no_grad():
        for frames, batch_targets in loader:
            frames = frames.to(device)
            previous = batch_targets.to(device) if checkpoint.get("use_prev_action") else None
            logits = model(frames, previous)
            targets.append(batch_targets.numpy())
            scores.append(torch.sigmoid(logits).cpu().numpy())
    if not targets:
        raise RuntimeError("No evaluation frames found for the checkpoint's saved validation split.")
    y_true = np.concatenate(targets, axis=0).astype(bool)
    y_score = np.concatenate(scores, axis=0)
    perilous_detector = PerilousDetector(config.get("perilous", {}))
    session_masks = {}
    perilous_window_frames = []
    for sample in dataset.samples:
        session_path, frame_index = sample[:2]
        if session_path not in session_masks:
            session_frames, _, metadata = load_session(session_path, config)
            session_masks[session_path], _ = perilous_window_mask(
                session_frames, perilous_detector, float(metadata.get("fps", 30))
            )
        perilous_window_frames.append(bool(session_masks[session_path][frame_index]))
    perilous_window_frames = np.asarray(perilous_window_frames, dtype=bool)
    print("| Output | Precision | Recall | F1 | TP | FP | FN | TN |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    thresholds = {}
    per_output_f1 = {}
    output_thresholds = {}
    for i, name in enumerate(names):
        threshold, _ = optimal_threshold(y_true[:, i], y_score[:, i])
        output_thresholds[name] = threshold
        predicted = y_score[:, i] >= threshold
        tn, fp, fn, tp = confusion_matrix(y_true[:, i], predicted, labels=[False, True]).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f"| {name} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {tp} | {fp} | {fn} | {tn} |")
        thresholds[name] = {"threshold": threshold}
        per_output_f1[name] = f1
    print("\nPerilous-window recall (using each output's F1-optimal threshold):")
    if np.any(perilous_window_frames):
        print("| Output | Recall | Positive frames |")
        print("|---|---:|---:|")
        for i, name in enumerate(names):
            mask = perilous_window_frames
            positives = int(np.sum(y_true[mask, i]))
            true_positives = int(np.sum((y_score[mask, i] >= output_thresholds[name]) & y_true[mask, i]))
            recall = true_positives / positives if positives else 0.0
            print(f"| {name} | {recall:.3f} | {positives} |")
    else:
        print("No perilous cue windows were detected in the saved validation split.")
    exact_match = float(np.mean(np.all((y_score >= 0.5) == y_true, axis=1)))
    print(f"Exact-match accuracy (secondary): {exact_match:.3%}")
    write_json_atomic(thresholds_path, thresholds)
    run_info_path = run_dir / "run_info.json"
    run_info = {}
    if run_info_path.is_file():
        run_info = json.loads(run_info_path.read_text(encoding="utf-8"))
    else:
        run_info = {
            "run_name": run_dir.name,
            "data_batches_used": [],
            "config": config,
            "seed": seed,
        }
    run_info["per_output_f1"] = per_output_f1
    run_info["evaluated_checkpoint"] = checkpoint_path.name
    run_info["thresholds_file"] = thresholds_path.name
    run_info["evaluation_seed"] = seed
    write_json_atomic(run_info_path, run_info)
    print(f"Saved thresholds: {thresholds_path}")
    print(f"Updated run info: {run_info_path}")


if __name__ == "__main__":
    main()
