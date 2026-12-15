from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

from sekiro_common import SmallCNN, active_outputs, load_config, save_session
from record import next_session
from play import VirtualController, create_screen_capture, send_actions
from fetch_model import get_run_dirs, resolve_local_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="Local model run name (default: models/latest.txt)")
    parser.add_argument("--data-dir", default="data_dagger")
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

    import pygame
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise RuntimeError("No controller found.")
    physical = pygame.joystick.Joystick(0)
    physical.init()
    virtual = None if args.dry_run else VirtualController()
    stop_event = threading.Event()
    takeover = {"value": False}
    recording = {"frames": [], "actions": [], "start": None, "dir": None}
    from pynput import keyboard
    def on_press(key):
        try:
            name = key.name
        except AttributeError:
            name = None
        if name == "f10":
            stop_event.set()
            if virtual:
                virtual.release_all()
        elif name == "f11":
            takeover["value"] = not takeover["value"]
            if takeover["value"]:
                if virtual:
                    virtual.release_all()
                recording["dir"] = next_session(Path(args.data_dir))
                recording["start"] = time.perf_counter()
                recording["frames"], recording["actions"] = [], []
                print("Takeover ON: human control")
            else:
                save_takeover("loss")
                print("Takeover OFF")

    def save_takeover(outcome: str):
        if recording["dir"] is None:
            return
        meta = {"boss": "isshin", "outcome": outcome,
                "duration_s": round(time.perf_counter() - recording["start"], 3),
                "fps": int(config["record"]["fps"]),
                "frame_size": list(config["record"]["frame_size"]),
                "save_name": config["record"]["save_name"], "source": "dagger"}
        save_session(recording["dir"], np.asarray(recording["frames"], dtype=np.uint8),
                     recording["actions"], meta, config)
        print(f"Saved DAgger session: {recording['dir']}")
        recording["dir"] = None

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    baseline_axes = [physical.get_axis(i) for i in range(physical.get_numaxes())]
    baseline_buttons = [physical.get_button(i) for i in range(physical.get_numbuttons())]
    baseline_hats = [physical.get_hat(i) for i in range(physical.get_numhats())]
    buffer = []
    capture, close_capture = create_screen_capture(config)
    def preprocess(frame):
        buffer.append(frame)
        if len(buffer) > buffer_length:
            del buffer[:-buffer_length]
        while len(buffer) < buffer_length:
            buffer.insert(0, frame)
        selected_frames = buffer[::frame_stride]
        return torch.from_numpy(np.transpose(np.concatenate(selected_frames, axis=2), (2, 0, 1))[None].astype(np.float32) / 255.0).to(device)
    def infer(tensor):
        with torch.no_grad():
            return model(tensor, torch.zeros(1, len(names), device=device)) if checkpoint.get("use_prev_action") else model(tensor)
    try:
        fps = int(config["play"]["fps"])
        frame_budget = 1.0 / fps
        while not stop_event.is_set():
            start = time.perf_counter()
            pygame.event.pump()
            current_axes = [physical.get_axis(i) for i in range(physical.get_numaxes())]
            current_buttons = [physical.get_button(i) for i in range(physical.get_numbuttons())]
            current_hats = [physical.get_hat(i) for i in range(physical.get_numhats())]
            touched = (any(abs(a - b) > 0.15 for a, b in zip(current_axes, baseline_axes))
                       or current_buttons != baseline_buttons
                       or current_hats != baseline_hats)
            if touched and not takeover["value"]:
                takeover["value"] = True
                if virtual:
                    virtual.release_all()
                recording["dir"] = next_session(Path(args.data_dir))
                recording["start"] = time.perf_counter()
                recording["frames"], recording["actions"] = [], []
                print("Takeover ON: physical controller touch")
            frame = capture()
            tensor = preprocess(frame)
            probabilities = torch.sigmoid(infer(tensor)).detach().cpu().numpy().reshape(-1)
            if takeover["value"]:
                raw = {"buttons": [physical.get_button(i) for i in range(physical.get_numbuttons())],
                       "axes": [physical.get_axis(i) for i in range(physical.get_numaxes())],
                       "hat": physical.get_hat(0) if physical.get_numhats() else (0, 0)}
                recording["frames"].append(frame)
                recording["actions"].append(raw)
                if virtual:
                    virtual.release_all()
            elif not stop_event.is_set():
                send_actions(virtual, probabilities, names, threshold_map, args.dry_run)
            latency = time.perf_counter() - start
            print(f"FULL-loop latency: {latency*1000:.1f} ms")
            if latency > frame_budget:
                print(f"WARNING: latency exceeds frame budget {frame_budget*1000:.1f} ms")
            time.sleep(max(0.0, frame_budget - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        if virtual:
            virtual.release_all()
        if recording["dir"] is not None:
            save_takeover("loss")
        listener.stop()
        pygame.quit()
        close_capture()


if __name__ == "__main__":
    main()
