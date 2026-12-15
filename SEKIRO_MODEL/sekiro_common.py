from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
import yaml


ROOT = Path(__file__).resolve().parent


def forward_slash(path: str | Path) -> str:
    return Path(path).as_posix()


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    base = config.setdefault("record", {})
    base.setdefault("fps", 30)
    base.setdefault("frame_size", [160, 90])
    base.setdefault("save_name", "isshin")
    base.setdefault("deadzone", 0.5)
    base.setdefault("right_stick", False)
    training = config.setdefault("training", {})
    training.setdefault("frame_stack", 4)
    training.setdefault("frame_stride", 1)
    training.setdefault("perilous_weight", 3.0)
    training.setdefault("seed", 42)
    training.setdefault("include_outcomes", ["win", "loss"])
    training.setdefault("trim_loss_tail_seconds", 3.0)
    training.setdefault("win_weight", 2.0)
    training.setdefault("idle_keep_ratio", 0.12)
    training.setdefault("use_prev_action", False)
    training.setdefault("batch_size", 32)
    training.setdefault("epochs", 30)
    training.setdefault("learning_rate", 1e-3)
    training.setdefault("patience", 3)
    training.setdefault("num_workers", 0)
    training.setdefault("mixed_precision", True)
    config.setdefault("play", {})
    config["play"].setdefault("fps", 30)
    config["play"].setdefault("max_actions_per_second", 12)
    config["play"].setdefault("hysteresis", 0.1)
    config.setdefault("reward", {})
    config["reward"].setdefault("hit_taken", -5.0)
    config["reward"].setdefault("final_death", -10.0)
    config["reward"].setdefault("boss_hit", 1.0)
    config["reward"].setdefault("boss_defeated", 10.0)
    config["reward"].setdefault("posture_break", 2.0)
    config["reward"].setdefault("time_penalty_per_second", -0.01)
    config["reward"].setdefault("resurrection_prompt_seconds", 5.0)
    config["reward"].setdefault("count_resurrection_as_death_only_after_prompt", True)
    config.setdefault("reward_rois", {})
    config.setdefault("combo_window_frames", 4)
    config.setdefault("exclude_sessions", [])
    return config


def load_button_map(path: str | Path | None = None) -> dict:
    button_path = Path(path) if path else ROOT / "button_map.json"
    with button_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def disabled_actions(config: dict, button_map: Mapping[str, str] | None = None) -> set[str]:
    names = set(config.get("disabled_actions", []))
    names.update(name for name in (button_map or load_button_map()).values()
                 if name.startswith("unused"))
    return names


def active_outputs(config: dict | None = None, button_map: Mapping[str, str] | None = None) -> list[str]:
    config = config or load_config()
    mapping = button_map or load_button_map()
    disabled = disabled_actions(config, mapping)
    names = [name for name in mapping.values()
             if name not in disabled and not name.startswith("unused")]
    if "sakura_dance" not in disabled:
        names.append("sakura_dance")
    return names


def raw_axis_to_normalized(value: float) -> float:
    return float((float(value) + 1.0) / 2.0)


def raw_to_outputs(raw: Mapping, config: dict, button_map: Mapping[str, str] | None = None) -> dict[str, float]:
    mapping = button_map or load_button_map()
    values = np.asarray(raw.get("axes", []), dtype=np.float32).reshape(-1)
    buttons = np.asarray(raw.get("buttons", []), dtype=np.float32).reshape(-1)
    hat = tuple(raw.get("hat", (0, 0)))
    result = {name: 0.0 for name in active_outputs(config, mapping)}

    def axis(index: int) -> float:
        return float(values[index]) if index < len(values) else 0.0

    def button(index: int) -> bool:
        return index < len(buttons) and bool(buttons[index])

    for raw_label, name in mapping.items():
        if raw_label.startswith("btn") and name in result:
            index = int(raw_label[3:])
            result[name] = float(button(index))
        elif raw_label == "hat_up" and name in result:
            result[name] = float(hat[1] == 1)
        elif raw_label == "hat_down" and name in result:
            result[name] = float(hat[1] == -1)
        elif raw_label == "hat_left" and name in result:
            result[name] = float(hat[0] == -1)
        elif raw_label == "hat_right" and name in result:
            result[name] = float(hat[0] == 1)
        elif raw_label == "trigger_left" and name in result:
            result[name] = raw_axis_to_normalized(axis(4))
        elif raw_label == "trigger_right" and name in result:
            result[name] = raw_axis_to_normalized(axis(5))

    deadzone = float(config.get("record", {}).get("deadzone", 0.5))
    if "move_left" in result:
        result["move_left"] = float(axis(0) < -deadzone)
    if "move_right" in result:
        result["move_right"] = float(axis(0) > deadzone)
    if "move_up" in result:
        result["move_up"] = float(axis(1) < -deadzone)
    if "move_down" in result:
        result["move_down"] = float(axis(1) > deadzone)
    return result


def outputs_to_vector(outputs: Mapping[str, float], names: Sequence[str]) -> np.ndarray:
    return np.asarray([float(outputs.get(name, 0.0)) for name in names], dtype=np.float32)


def derive_sakura_dance(
    outputs: np.ndarray,
    names: Sequence[str],
    combo_window_frames: int = 4,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    if combo_window_frames < 0:
        raise ValueError("combo_window_frames must be non-negative")
    result = np.asarray(outputs, dtype=np.float32).copy()
    if result.ndim != 2 or result.shape[1] != len(names):
        raise ValueError("outputs must be a 2D array with one column per name")
    if "deflect" not in names or "attack_thrust" not in names:
        return result, []
    deflect_index = names.index("deflect")
    attack_index = names.index("attack_thrust")
    if "sakura_dance" not in names:
        result = np.concatenate(
            (result, np.zeros((len(result), 1), dtype=np.float32)), axis=1
        )
        dance_index = result.shape[1] - 1
    else:
        dance_index = names.index("sakura_dance")
        result[:, dance_index] = 0.0

    events: list[dict[str, int]] = []
    previous_deflect = False
    previous_attack = False
    last_deflect_press: int | None = None
    last_attack_press: int | None = None
    active = False
    event: dict[str, int] | None = None

    for frame_index in range(len(result)):
        deflect = bool(result[frame_index, deflect_index] >= 0.5)
        attack = bool(result[frame_index, attack_index] >= 0.5)
        deflect_pressed = deflect and not previous_deflect
        attack_pressed = attack and not previous_attack
        if deflect_pressed:
            last_deflect_press = frame_index
        if attack_pressed:
            last_attack_press = frame_index

        if active and not (deflect and attack):
            if event is not None:
                event["end_frame"] = frame_index - 1
                event["hold_frames"] = event["end_frame"] - event["start_frame"] + 1
                events.append(event)
            active = False
            event = None

        if (not active and deflect and attack and (deflect_pressed or attack_pressed)
                and last_deflect_press is not None and last_attack_press is not None
                and abs(last_deflect_press - last_attack_press) <= combo_window_frames):
            active = True
            event = {
                "start_frame": frame_index,
                "end_frame": frame_index,
                "hold_frames": 0,
                "deflect_press_frame": last_deflect_press,
                "attack_press_frame": last_attack_press,
                "delay_frames": abs(last_deflect_press - last_attack_press),
            }

        if active:
            result[frame_index, dance_index] = 1.0
            result[frame_index, deflect_index] = 0.0
            result[frame_index, attack_index] = 0.0

        previous_deflect = deflect
        previous_attack = attack

    if active and event is not None:
        event["end_frame"] = len(result) - 1
        event["hold_frames"] = event["end_frame"] - event["start_frame"] + 1
        events.append(event)
    return result, events


def ensure_active_output_schema(
    outputs: np.ndarray,
    config: dict | None = None,
) -> np.ndarray:
    config = config or load_config()
    names = active_outputs(config)
    base_names = [name for name in names if name != "sakura_dance"]
    values = np.asarray(outputs, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Saved action outputs must be a 2D array")
    if values.shape[1] == len(names):
        return values
    if values.shape[1] != len(base_names):
        raise ValueError(
            f"Action output width {values.shape[1]} does not match expected "
            f"{len(base_names)} legacy or {len(names)} current labels"
        )
    return derive_sakura_dance(
        values,
        base_names,
        int(config.get("combo_window_frames", 4)),
    )[0]


def vgamepad_table() -> dict[str, str]:
    return {
        "move_left": "left stick X=-1",
        "move_right": "left stick X=+1",
        "move_up": "left stick Y=+1",
        "move_down": "left stick Y=-1",
        "jump": "A",
        "dodge_run": "B",
        "deflect": "LB",
        "attack_thrust": "RB",
        "heal": "D-pad up",
        "sakura_dance": "LB + RB (together)",
    }


def list_sessions(data_dirs: Iterable[str | Path]) -> list[Path]:
    sessions = []
    for base in data_dirs:
        base = Path(base)
        if not base.exists():
            continue
        sessions.extend(sorted(p for p in base.glob("session_*") if p.is_dir()))
    return sessions


def excluded_session_names(config: dict | None = None) -> set[str]:
    config = config or load_config()
    return {Path(str(name)).name for name in config.get("exclude_sessions", [])}


def filter_excluded_sessions(
    sessions: Iterable[Path],
    config: dict | None = None,
) -> list[Path]:
    excluded = excluded_session_names(config)
    return [session for session in sessions if session.name not in excluded]


def load_session(
    session_dir: str | Path,
    config: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    session_dir = Path(session_dir)
    meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    frame_chunks = sorted(session_dir.glob("frames_*.npz"))
    raw_chunks = sorted(session_dir.glob("actions_*.npz"))
    if not frame_chunks:
        frame_chunks = sorted(session_dir.glob("frames/*.npz"))
    if not raw_chunks:
        raw_chunks = sorted(session_dir.glob("actions/*.npz"))
    frames = np.concatenate([np.load(p)["frames"] for p in frame_chunks], axis=0) if frame_chunks else np.empty((0,))
    if raw_chunks:
        outputs = np.concatenate([np.load(p)["outputs"] for p in raw_chunks], axis=0)
    else:
        npz = np.load(session_dir / "actions.npz")
        outputs = npz["outputs"]
    outputs = ensure_active_output_schema(outputs, config)
    return frames, outputs, meta


def load_sakura_events(
    session_dir: str | Path,
    config: dict | None = None,
) -> list[dict[str, int]]:
    session_dir = Path(session_dir)
    event_path = session_dir / "sakura_events.json"
    if event_path.is_file():
        return json.loads(event_path.read_text(encoding="utf-8"))
    config = config or load_config()
    action_chunks = sorted(session_dir.glob("actions_*.npz"))
    if not action_chunks:
        action_chunks = sorted(session_dir.glob("actions/*.npz"))
    if action_chunks:
        outputs = np.concatenate([np.load(path)["outputs"] for path in action_chunks], axis=0)
    else:
        action_file = session_dir / "actions.npz"
        if not action_file.is_file():
            return []
        outputs = np.load(action_file)["outputs"]
    names = active_outputs(config)
    base_names = [name for name in names if name != "sakura_dance"]
    if outputs.ndim == 2 and outputs.shape[1] == len(base_names):
        return derive_sakura_dance(
            outputs, base_names, int(config.get("combo_window_frames", 4))
        )[1]
    return []


def save_session(session_dir: str | Path, frames: np.ndarray, raw_actions: Sequence[Mapping],
                 meta: dict, config: dict | None = None, chunk_size: int = 300) -> None:
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    config = config or load_config()
    names = active_outputs(config)
    vectors = np.asarray([outputs_to_vector(raw_to_outputs(raw, config), names) for raw in raw_actions], dtype=np.float32)
    vectors, sakura_events = derive_sakura_dance(
        vectors, names, int(config.get("combo_window_frames", 4))
    )
    for start in range(0, max(1, len(frames)), chunk_size):
        end = min(start + chunk_size, len(frames))
        np.savez_compressed(session_dir / f"frames_{start:06d}.npz", frames=np.asarray(frames[start:end], dtype=np.uint8))
        np.savez_compressed(session_dir / f"actions_{start:06d}.npz", outputs=vectors[start:end])
    (session_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (session_dir / "sakura_events.json").write_text(
        json.dumps(sakura_events, indent=2), encoding="utf-8"
    )


class SekiroDataset(Dataset):
    def __init__(self, data_dirs: Iterable[str | Path], config: dict | None = None,
                 session_names: Sequence[str] | None = None, train: bool = False,
                 cue_detector: Callable[[np.ndarray], bool] | None = None,
                 perilous_weight: float = 1.0, return_weights: bool = False):
        self.config = config or load_config()
        self.names = active_outputs(self.config)
        self.stack = int(self.config["training"]["frame_stack"])
        self.stride = int(self.config["training"]["frame_stride"])
        if self.stack < 1 or self.stride < 1:
            raise ValueError("frame_stack and frame_stride must be positive integers")
        self.train = train
        self.return_weights = return_weights
        if perilous_weight < 1.0:
            raise ValueError("perilous_weight must be at least 1.0")
        sessions = list_sessions(data_dirs)
        if session_names is not None:
            wanted = set(session_names)
            sessions = [p for p in sessions if p.as_posix() in wanted or p.name in wanted]
        self.sessions = []
        self.samples = []
        for session in sessions:
            frames, outputs, meta = load_session(session, self.config)
            if meta.get("outcome") not in self.config["training"]["include_outcomes"]:
                continue
            total = len(frames)
            trim = float(self.config["training"]["trim_loss_tail_seconds"])
            if meta.get("outcome") == "loss" and trim > 0:
                total = max(0, total - int(trim * float(meta.get("fps", 30))))
            if total == 0:
                continue
            sample_weights = np.ones(total, dtype=np.float32)
            if cue_detector is not None and perilous_weight > 1.0:
                fps = float(meta.get("fps", 30))
                before = int(round(0.5 * fps))
                after = int(round(1.0 * fps))
                cue_indices = []
                previous = False
                for frame_index in range(total):
                    present = bool(cue_detector(frames[frame_index]))
                    if present and not previous:
                        cue_indices.append(frame_index)
                    previous = present
                for cue_index in cue_indices:
                    start = max(0, cue_index - before)
                    end = min(total, cue_index + after + 1)
                    sample_weights[start:end] = np.maximum(
                        sample_weights[start:end], perilous_weight
                    )
            for index in range(total):
                if not train:
                    self.samples.append((session.as_posix(), index, float(sample_weights[index])))
                    continue
                is_idle = not np.any(outputs[index])
                keep = random.random() <= float(self.config["training"]["idle_keep_ratio"])
                if not is_idle or keep or sample_weights[index] > 1.0:
                    self.samples.append((session.as_posix(), index, float(sample_weights[index])))
            self.sessions.append(session)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        session_path, index, sample_weight = self.samples[idx]
        frames, outputs, _ = load_session(session_path, self.config)
        indices = [max(0, index - (self.stack - 1 - j) * self.stride) for j in range(self.stack)]
        stacked = np.concatenate([np.asarray(frames[i], dtype=np.uint8) for i in indices], axis=2)
        stacked = np.transpose(stacked, (2, 0, 1)).astype(np.float32) / 255.0
        sample = torch.from_numpy(stacked.copy()), torch.from_numpy(outputs[index].copy())
        if self.return_weights:
            return (*sample, torch.tensor(sample_weight, dtype=torch.float32))
        return sample


class SmallCNN(torch.nn.Module):
    def __init__(self, output_count: int, frame_stack: int, use_prev_action: bool = False):
        super().__init__()
        self.use_prev_action = use_prev_action
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3 * frame_stack, 24, 5, stride=2, padding=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(24, 48, 3, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(48, 64, 3, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
        )
        head_input = 64 + output_count if use_prev_action else 64
        self.head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(head_input, output_count))

    def forward(self, frames: torch.Tensor, previous: torch.Tensor | None = None) -> torch.Tensor:
        features = self.features(frames).flatten(1)
        if self.use_prev_action:
            if previous is None:
                previous = torch.zeros(features.shape[0], self.head[1].in_features - features.shape[1],
                                       device=features.device)
            features = torch.cat((features, previous), dim=1)
        return self.head(features)


def pos_weight_from_targets(targets: np.ndarray, max_weight: float = 50.0) -> torch.Tensor:
    positive = targets.sum(axis=0)
    negative = targets.shape[0] - positive
    weights = np.ones(targets.shape[1], dtype=np.float32)
    for i, count in enumerate(positive):
        weights[i] = 1.0 if count <= 0 else float(min(max_weight, negative[i] / max(count, 1.0)))
    return torch.from_numpy(weights)
