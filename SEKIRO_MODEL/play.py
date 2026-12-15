from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from typing import Any

import numpy as np
import torch

from sekiro_common import (SmallCNN, active_outputs, load_config, vgamepad_table)
from fetch_model import get_run_dirs, resolve_local_run


def apply_smoothing(previous: np.ndarray | None, current: np.ndarray, held: set[str], names: list[str],
                    hysteresis: float = 0.1) -> np.ndarray:
    current = current.copy()
    for i, name in enumerate(names):
        if name in {"dodge_run", "attack_thrust", "deflect", "sakura_dance"}:
            continue
        current[i] = 1.0 if current[i] >= (0.5 + hysteresis) else (
            0.0 if previous is None or previous[i] < (0.5 - hysteresis) else previous[i])
    return current


def send_actions(controller, actions: np.ndarray, names: list[str], threshold_map: dict,
                 dry_run: bool = False) -> None:
    active = {name: bool(actions[i] >= threshold_map.get(name, {}).get("threshold", 0.5))
              for i, name in enumerate(names)}
    if active.get("sakura_dance", False):
        active["deflect"] = True
        active["attack_thrust"] = True
    disabled = {"unused", "lock_on", "prosthetic_tool"}
    if dry_run:
        print(active)
        return
    if hasattr(controller, "set_actions"):
        controller.set_actions({
            name: on for name, on in active.items()
            if name not in disabled and not name.startswith("unused")
        })
        return
    for name, on in active.items():
        if name in disabled or name.startswith("unused"):
            continue
        if hasattr(controller, "set"):
            controller.set(name, on)


class ActionRateLimiter:
    def __init__(self, max_actions_per_second: float):
        if max_actions_per_second < 0:
            raise ValueError("max_actions_per_second must be non-negative")
        self.max_actions_per_second = float(max_actions_per_second)
        self.activation_times: deque[float] = deque()

    def apply(
        self,
        previous: np.ndarray | None,
        current: np.ndarray,
        names: list[str],
        threshold_map: dict,
        now: float,
    ) -> np.ndarray:
        result = current.copy()
        if self.max_actions_per_second <= 0:
            return result
        while self.activation_times and now - self.activation_times[0] >= 1.0:
            self.activation_times.popleft()

        thresholds = np.asarray([
            float(threshold_map.get(name, {}).get("threshold", 0.5)) for name in names
        ])
        was_active = (
            previous >= thresholds if previous is not None
            else np.zeros(len(names), dtype=bool)
        )
        is_active = result >= thresholds
        dance_index = names.index("sakura_dance") if "sakura_dance" in names else -1

        if dance_index >= 0 and is_active[dance_index]:
            if not was_active[dance_index]:
                self.activation_times.append(now)
            result[dance_index] = max(result[dance_index], thresholds[dance_index])
            for name in ("deflect", "attack_thrust"):
                if name in names:
                    result[names.index(name)] = max(
                        result[names.index(name)], thresholds[names.index(name)]
                    )
            return result

        for index, name in enumerate(names):
            if not is_active[index] or was_active[index] or name == "sakura_dance":
                continue
            if len(self.activation_times) >= self.max_actions_per_second:
                result[index] = min(result[index], np.nextafter(thresholds[index], -np.inf))
            else:
                self.activation_times.append(now)
        return result


class VirtualController:
    def __init__(self):
        import vgamepad as vg
        self.vg = vg
        self.gamepad = vg.VX360Gamepad()
        self.left_x = self.left_y = 0.0

    def set(self, name: str, on: bool):
        vg = self.vg
        if name == "move_left":
            self.left_x = -32767 if on else 0
            self.gamepad.left_joystick(x_value=self.left_x, y_value=int(self.left_y))
        elif name == "move_right":
            self.left_x = 32767 if on else 0
            self.gamepad.left_joystick(x_value=self.left_x, y_value=int(self.left_y))
        elif name == "move_up":
            self.left_y = 32767 if on else 0
            self.gamepad.left_joystick(x_value=int(self.left_x), y_value=self.left_y)
        elif name == "move_down":
            self.left_y = -32767 if on else 0
            self.gamepad.left_joystick(x_value=int(self.left_x), y_value=self.left_y)
        elif name == "jump":
            self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A) if on else self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
        elif name == "dodge_run":
            self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_B) if on else self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
        elif name == "deflect":
            self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER) if on else self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
        elif name == "attack_thrust":
            self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER) if on else self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
        elif name == "heal":
            self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP) if on else self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP)
        elif name == "sakura_dance":
            if on:
                self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
                self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
            else:
                self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
                self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
        self.gamepad.update()

    def set_actions(self, actions: dict[str, bool]):
        vg = self.vg
        if actions.get("sakura_dance", False):
            actions = dict(actions)
            actions["deflect"] = True
            actions["attack_thrust"] = True
        self.left_x = 32767 * (
            int(actions.get("move_right", False)) - int(actions.get("move_left", False))
        )
        self.left_y = 32767 * (
            int(actions.get("move_up", False)) - int(actions.get("move_down", False))
        )
        self.gamepad.left_joystick(x_value=int(self.left_x), y_value=int(self.left_y))
        button_controls = {
            "jump": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
            "dodge_run": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
            "deflect": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
            "attack_thrust": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
            "heal": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
        }
        for name, button in button_controls.items():
            if actions.get(name, False):
                self.gamepad.press_button(button)
            else:
                self.gamepad.release_button(button)
        self.gamepad.update()

    def release_all(self):
        self.left_x = self.left_y = 0.0
        self.gamepad.reset()
        self.gamepad.update()


def create_screen_capture(config):
    import cv2
    camera: Any
    try:
        import dxcam
        camera = dxcam.create(output_idx=0, output_color="BGR")
    except Exception:
        import mss
        camera = mss.mss()
        camera_mss = True
    else:
        camera_mss = False

    width, height = map(int, config["record"]["frame_size"])

    def capture():
        if camera_mss:
            frame = np.asarray(camera.grab(camera.monitors[1]), dtype=np.uint8)[..., :3]
        else:
            frame = camera.get_latest_frame()
        if frame is None:
            return np.zeros((height, width, 3), dtype=np.uint8)
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)[..., :3]

    def close():
        if camera_mss and hasattr(camera, "close"):
            camera.close()

    return capture, close


def start_rl_hotkeys(stop_event, start_event, controller):
    from pynput import keyboard

    def on_press(key):
        try:
            name = key.name
        except AttributeError:
            name = None
        if name == "f10":
            stop_event.set()
            if controller is not None:
                controller.release_all()
        elif name == "f6":
            start_event.set()

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    return listener


def run_loop(stop_event, capture, preprocess, infer, controller, threshold_map, names,
             fps=30, dry_run=False, paused=False, on_pause=None,
             max_actions_per_second=0.0):
    frame_budget = 1.0 / fps
    previous = None
    rate_limiter = ActionRateLimiter(max_actions_per_second)
    try:
        while not stop_event.is_set():
            loop_start = time.perf_counter()
            frame = capture()
            tensor = preprocess(frame)
            logits = infer(tensor)
            probabilities = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            paused_value = paused.get("value", True) if isinstance(paused, dict) else paused
            if not paused_value:
                if stop_event.is_set():
                    break
                smoothed = apply_smoothing(previous, probabilities, set(), names)
                previous = rate_limiter.apply(
                    previous, smoothed, names, threshold_map, time.perf_counter()
                )
                if stop_event.is_set():
                    break
                send_actions(controller, previous, names, threshold_map, dry_run)
            latency = time.perf_counter() - loop_start
            print(f"FULL-loop latency: {latency*1000:.1f} ms")
            if latency > frame_budget:
                print(f"WARNING: latency exceeds frame budget {frame_budget*1000:.1f} ms")
            time.sleep(max(0.0, frame_budget - (time.perf_counter() - loop_start)))
    except KeyboardInterrupt:
        raise
    finally:
        if hasattr(controller, "release_all"):
            controller.release_all()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="Local model run name (default: models/latest.txt)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    _, local_runs_dir = get_run_dirs(config)
    run_name, run_dir = resolve_local_run(local_runs_dir, args.run)
    checkpoint_path = run_dir / "best.pt"
    thresholds_path = run_dir / "thresholds.json"
    print(f"Model run: {run_name}")
    names = active_outputs(config)
    print(f"Active outputs ({len(names)}): {names}")
    print("| raw label -> name -> vgamepad control |")
    print("|---|---|---|")
    table = vgamepad_table()
    raw_name_map = {"jump": "btn0", "dodge_run": "btn1", "deflect": "btn4",
                    "attack_thrust": "btn5", "heal": "hat_up",
                    "sakura_dance": "btn4 + btn5"}
    for name, control in table.items():
        print(f"| {raw_name_map.get(name, name)} -> {name} -> {control} |")

    threshold_map = json.loads(thresholds_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("active_outputs") != names:
        raise ValueError(
            "Model run output labels do not match this project. "
            "Retrain and evaluate after adding sakura_dance."
        )
    stack = int(checkpoint.get("frame_stack", config["training"]["frame_stack"]))
    frame_stride = int(checkpoint.get("config", config)["training"]["frame_stride"])
    buffer_length = (stack - 1) * frame_stride + 1
    model = SmallCNN(len(names), stack, bool(checkpoint.get("use_prev_action", False))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    capture, close_capture = create_screen_capture(config)
    controller = None if args.dry_run else VirtualController()
    stop_event = threading.Event()
    paused = {"value": True}
    from pynput import keyboard
    def on_press(key):
        try:
            name = key.name
        except AttributeError:
            name = None
        if name == "f10":
            stop_event.set()
            if controller:
                controller.release_all()
        elif name == "f9":
            paused["value"] = not paused["value"]
            print("PAUSED" if paused["value"] else "PLAYING")
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    buffer = []
    def preprocess(frame):
        buffer.append(frame)
        if len(buffer) > buffer_length:
            del buffer[:-buffer_length]
        while len(buffer) < buffer_length:
            buffer.insert(0, frame)
        stacked = np.concatenate(buffer[::frame_stride], axis=2)
        tensor = np.transpose(stacked, (2, 0, 1))[None].astype(np.float32) / 255.0
        return torch.from_numpy(tensor).to(device)
    def infer(tensor):
        with torch.no_grad():
            return model(tensor, torch.zeros(1, len(names), device=device)) if checkpoint.get("use_prev_action") else model(tensor)
    try:
        run_loop(stop_event, capture, preprocess, infer, controller, threshold_map, names,
                 fps=int(config["play"]["fps"]), dry_run=args.dry_run, paused=paused["value"],
                 max_actions_per_second=float(config["play"]["max_actions_per_second"]))
    finally:
        listener.stop()
        if controller:
            controller.release_all()
        close_capture()


if __name__ == "__main__":
    main()
