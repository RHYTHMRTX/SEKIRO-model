from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from sekiro_common import ROOT, load_config
import yaml


def measure_roi(frame: np.ndarray, roi: Sequence[int]) -> float:
    x, y, w, h = map(int, roi)
    if w <= 0 or h <= 0:
        return 0.0
    crop = np.asarray(frame)[y:y+h, x:x+w]
    if crop.size == 0:
        return 0.0
    if crop.ndim == 3:
        return float(np.mean(np.max(crop, axis=2)))
    return float(np.mean(crop))


class RewardDetector:
    def __init__(self, rois: dict, config: dict):
        self.rois = rois
        self.config = config

    def detect(self, frame: np.ndarray) -> dict:
        gray = np.asarray(frame)
        return {
            "player_vitality": measure_roi(gray, self.rois.get("player_vitality", [0, 0, 0, 0])),
            "player_posture": measure_roi(gray, self.rois.get("player_posture", [0, 0, 0, 0])),
            "boss_vitality": measure_roi(gray, self.rois.get("boss_vitality", [0, 0, 0, 0])),
            "boss_posture": measure_roi(gray, self.rois.get("boss_posture", [0, 0, 0, 0])),
            "death_screen": bool(np.mean(gray) < 12),
        }

    def bars_detected(self, frame: np.ndarray) -> bool:
        image = np.asarray(frame)
        for name in ("player_vitality", "boss_vitality"):
            roi = self.rois.get(name, [0, 0, 0, 0])
            if len(roi) != 4:
                return False
            x, y, width, height = map(int, roi)
            if width <= 0 or height <= 0:
                return False
            crop = image[y:y + height, x:x + width]
            if crop.size == 0:
                return False
            brightness = np.max(crop, axis=2) if crop.ndim == 3 else crop
            if float(np.mean(brightness > 28)) < 0.02:
                return False
        return True

    def debug_save(self, frame: np.ndarray, path: str) -> dict:
        import cv2
        annotated = np.asarray(frame).copy()
        values = self.detect(frame)
        for name in ("player_vitality", "player_posture", "boss_vitality", "boss_posture"):
            roi = self.rois.get(name, [0, 0, 0, 0])
            x, y, w, h = map(int, roi)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(annotated, name, (x, max(y-5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        perilous = PerilousDetector(self.config.get("perilous", {}))
        roi = perilous.roi
        x, y, w, h = roi
        cue = perilous.detect_perilous(frame)
        if w > 0 and h > 0:
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(annotated, f"perilous={cue}", (x, max(y-5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(str(path), annotated)
        return values


class PerilousDetector:
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.roi = tuple(map(int, config.get("roi", [0, 0, 0, 0])))
        self.red_min = int(config.get("red_min", 150))
        self.green_max = int(config.get("green_max", 120))
        self.blue_max = int(config.get("blue_max", 140))
        self.red_green_delta = int(config.get("red_green_delta", 40))
        self.min_red_fraction = float(config.get("min_red_fraction", 0.025))
        self.color_order = str(config.get("color_order", "BGR")).upper()
        if len(self.roi) != 4:
            raise ValueError("Perilous ROI must be [x, y, width, height]")
        if self.color_order not in {"RGB", "BGR"}:
            raise ValueError("Perilous color_order must be RGB or BGR")
        if not 0.0 <= self.min_red_fraction <= 1.0:
            raise ValueError("min_red_fraction must be between 0 and 1")

    def detect_perilous(self, frame: np.ndarray) -> bool:
        image = np.asarray(frame)
        x, y, width, height = self.roi
        if image.ndim != 3 or image.shape[2] < 3 or x < 0 or y < 0 or width <= 0 or height <= 0:
            return False
        crop = image[y:y + height, x:x + width, :3]
        if crop.size == 0:
            return False
        if self.color_order == "RGB":
            red, green, blue = crop[..., 0], crop[..., 1], crop[..., 2]
        else:
            blue, green, red = crop[..., 0], crop[..., 1], crop[..., 2]
        red_pixels = (
            (red >= self.red_min)
            & (green <= self.green_max)
            & (blue <= self.blue_max)
            & ((red.astype(np.int16) - green.astype(np.int16)) >= self.red_green_delta)
        )
        return float(np.mean(red_pixels)) >= self.min_red_fraction


def perilous_window_mask(
    frames: np.ndarray,
    detector: PerilousDetector,
    fps: float,
    before_seconds: float = 0.5,
    after_seconds: float = 1.0,
) -> tuple[np.ndarray, list[int]]:
    if fps <= 0:
        raise ValueError("fps must be positive")
    cue_indices = []
    previous = False
    for index, frame in enumerate(frames):
        present = detector.detect_perilous(frame)
        if present and not previous:
            cue_indices.append(index)
        previous = present
    mask = np.zeros(len(frames), dtype=bool)
    before = int(round(before_seconds * fps))
    after = int(round(after_seconds * fps))
    for cue_index in cue_indices:
        start = max(0, cue_index - before)
        end = min(len(frames), cue_index + after + 1)
        mask[start:end] = True
    return mask, cue_indices


def score_sequence(states: Sequence[dict], fps: float = 30.0, config: dict | None = None) -> float:
    config = config or load_config()["reward"]
    score = -0.01 * len(states) / fps
    previous = None
    final_death_counted = False
    for state in states:
        if previous is not None:
            player_drop = previous["player_vitality"] - state["player_vitality"]
            if player_drop > 1:
                score += float(config["hit_taken"])
            boss_drop = previous["boss_vitality"] - state["boss_vitality"]
            if boss_drop > 1:
                score += float(config["boss_hit"])
            player_posture_drop = previous["boss_posture"] - state["boss_posture"]
            if player_posture_drop > 20:
                score += float(config["posture_break"])
        if state.get("boss_defeated") and not (previous or {}).get("boss_defeated"):
            score += float(config["boss_defeated"])
        if state.get("final_death") and not final_death_counted:
            score += float(config["final_death"])
            final_death_counted = True
        previous = state
    return float(score)


def calibrate(image_path: str) -> dict:
    import cv2
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)
    rois = {}
    names = ("player_vitality", "player_posture", "boss_vitality", "boss_posture", "perilous_kanji")
    clone = image.copy()
    for name in names:
        print(f"Drag a rectangle for {name}, then press Enter/Space; Esc skips")
        roi = cv2.selectROI(name, clone, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(name)
        values = [int(v) for v in roi]
        rois[name] = values
    cv2.destroyAllWindows()
    return rois


def save_calibrated_rois(rois: dict, config_path: Path) -> None:
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
    else:
        config = {}
    reward_rois = config.setdefault("reward_rois", {})
    perilous_roi = rois.pop("perilous_kanji", None)
    reward_rois.update(rois)
    perilous = config.setdefault("perilous", {})
    if perilous_roi is not None:
        perilous["roi"] = perilous_roi
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--calibrate", metavar="SCREENSHOT")
    parser.add_argument("--image")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--output", default="reward_debug.png")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.calibrate:
        rois = calibrate(args.calibrate)
        config_path = Path(args.config) if args.config else ROOT / "config.yaml"
        save_calibrated_rois(rois, config_path)
        print(json.dumps(rois, indent=2))
        print(f"Saved calibrated ROIs to {config_path}")
        return
    rois = config.get("reward_rois", {})
    detector = RewardDetector(rois, config)
    if args.image:
        import cv2
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(args.image)
        values = detector.debug_save(frame, args.output) if args.debug else detector.detect(frame)
        values["perilous_attack"] = PerilousDetector(config.get("perilous", {})).detect_perilous(frame)
        print(json.dumps(values))


if __name__ == "__main__":
    main()
