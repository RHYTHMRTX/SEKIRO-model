from __future__ import annotations

import argparse
import queue
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from sekiro_common import load_config, save_session


class ScreenCapture:
    def __init__(
        self,
        fps: int,
        monitor_index: int = 1,
        dxcam_factory: Callable | None = None,
        mss_factory: Callable | None = None,
        none_retries: int = 5,
        retry_delay: float = 0.02,
    ):
        self.fps = fps
        self.monitor_index = monitor_index
        self.dxcam_factory = dxcam_factory
        self.mss_factory = mss_factory
        self.none_retries = none_retries
        self.retry_delay = retry_delay
        self.backend = ""
        self.camera = None
        self._start_dxcam()

    def _start_dxcam(self) -> None:
        try:
            factory = self.dxcam_factory
            if factory is None:
                import dxcam
                factory = dxcam.create
            self.camera = factory(output_idx=max(0, self.monitor_index - 1), output_color="BGR")
            self.camera.start(target_fps=self.fps, video_mode=True)
            self.backend = "dxcam video mode"
            print(f"Screen capture: {self.backend} (output {max(0, self.monitor_index - 1)})")
        except Exception:
            print("DXCam initialization/start failed; traceback follows, trying MSS:")
            traceback.print_exc()
            self._start_mss()

    def _start_mss(self) -> None:
        try:
            factory = self.mss_factory
            if factory is None:
                import mss
                factory = mss.mss
            self.camera = factory()
            monitors = self.camera.monitors
            if self.monitor_index < 1 or self.monitor_index >= len(monitors):
                raise ValueError(
                    f"Monitor {self.monitor_index} is unavailable; MSS reports "
                    f"{max(0, len(monitors) - 1)} physical monitor(s)."
                )
            print(f"Screen capture: MSS monitor {self.monitor_index}: {monitors[self.monitor_index]}")
            self.backend = "mss"
        except Exception:
            print("MSS initialization failed; traceback follows:")
            traceback.print_exc()
            raise

    def _switch_to_mss(self, reason: str) -> None:
        print(f"WARNING: {reason}; switching screen capture to MSS.")
        if self.backend.startswith("dxcam") and self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                print("DXCam stop failed; traceback follows:")
                traceback.print_exc()
        self._start_mss()

    def capture(self) -> np.ndarray | None:
        if self.backend.startswith("dxcam"):
            for attempt in range(self.none_retries):
                try:
                    frame = self.camera.get_latest_frame()
                except Exception:
                    print("DXCam frame capture failed; traceback follows:")
                    traceback.print_exc()
                    self._switch_to_mss("DXCam raised while fetching a frame")
                    break
                if frame is not None:
                    return np.asarray(frame)
                if attempt + 1 < self.none_retries:
                    time.sleep(self.retry_delay)
            if self.backend.startswith("dxcam"):
                self._switch_to_mss(
                    f"DXCam returned None on {self.none_retries} consecutive reads"
                )
        try:
            shot = self.camera.grab(self.camera.monitors[self.monitor_index])
            if shot is None:
                return None
            return np.asarray(shot)
        except Exception:
            print("MSS frame capture failed; traceback follows:")
            traceback.print_exc()
            raise

    def close(self) -> None:
        if self.backend.startswith("dxcam") and self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                print("DXCam shutdown failed; traceback follows:")
                traceback.print_exc()
        elif self.camera is not None and hasattr(self.camera, "close"):
            self.camera.close()


def next_session(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    existing = [int(p.name.split("_")[1]) for p in root.glob("session_*") if p.name.split("_")[-1].isdigit()]
    number = max(existing, default=0) + 1
    while (root / f"session_{number:03d}").exists():
        number += 1
    return root / f"session_{number:03d}"


def controller_input_state(controller) -> dict[str, tuple]:
    return {
        "buttons": tuple(bool(controller.get_button(i)) for i in range(controller.get_numbuttons())),
        "axes": tuple(float(controller.get_axis(i)) for i in range(controller.get_numaxes())),
        "hats": tuple(tuple(controller.get_hat(i)) for i in range(controller.get_numhats())),
    }


def controller_state_changed(
    previous: dict[str, tuple] | None,
    current: dict[str, tuple],
    axis_threshold: float = 0.15,
) -> bool:
    if previous is None:
        return False
    if previous["buttons"] != current["buttons"] or previous["hats"] != current["hats"]:
        return True
    old_axes, new_axes = previous["axes"], current["axes"]
    return any(abs(old - new) >= axis_threshold for old, new in zip(old_axes, new_axes))


class ControllerInputTracker:
    def __init__(self, controller_name: str, axis_threshold: float = 0.15):
        self.controller_name = controller_name
        self.axis_threshold = axis_threshold
        self.event_count = 0
        self.started_at = 0.0
        self.last_input_monotonic: float | None = None
        self.last_input_wall_time: float | None = None
        self.previous_state: dict[str, tuple] | None = None

    def begin(self, now: float, state: dict[str, tuple]) -> None:
        self.event_count = 0
        self.started_at = now
        self.last_input_monotonic = None
        self.last_input_wall_time = None
        self.previous_state = state

    def observe(self, now: float, wall_time: float, state: dict[str, tuple]) -> bool:
        changed = controller_state_changed(self.previous_state, state, self.axis_threshold)
        self.previous_state = state
        if changed:
            self.event_count += 1
            self.last_input_monotonic = now
            self.last_input_wall_time = wall_time
        return changed

    def seconds_since_input(self, now: float) -> float:
        reference = self.last_input_monotonic
        if reference is None:
            reference = self.started_at
        return max(0.0, now - reference)

    def metadata(self, now: float) -> dict:
        wall_timestamp = (
            datetime.fromtimestamp(self.last_input_wall_time).astimezone().isoformat()
            if self.last_input_wall_time is not None
            else None
        )
        elapsed = (
            round(self.last_input_monotonic - self.started_at, 3)
            if self.last_input_monotonic is not None
            else None
        )
        return {
            "controller_name": self.controller_name,
            "controller_input_events": self.event_count,
            "last_controller_input_s": elapsed,
            "last_controller_input_at": wall_timestamp,
        }


def save_attempt_if_nonempty(
    session_dir: Path,
    frames: list[np.ndarray],
    actions: list[dict],
    metadata: dict,
    config: dict,
) -> bool:
    if not frames:
        print(
            "Attempt ended, but 0 frames were captured. "
            "No session folder was created; check screen capture and --test-capture."
        )
        return False
    if len(frames) != len(actions):
        raise ValueError(f"Frame/action count mismatch: {len(frames)} frames, {len(actions)} actions")
    save_session(session_dir, np.asarray(frames, dtype=np.uint8), actions, metadata, config)
    return True


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=2)
    elif frame.ndim == 3 and frame.shape[2] >= 3:
        frame = frame[..., :3]
    else:
        raise ValueError(f"Unexpected screen frame shape: {frame.shape}")
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def run_capture_test(
    capture: Callable[[], np.ndarray | None],
    duration: float = 3.0,
    preview_path: str | Path = "preview.png",
    fps: float = 30.0,
) -> dict:
    from PIL import Image
    if duration <= 0 or fps <= 0:
        raise ValueError("Capture test duration and FPS must be positive")
    start = time.perf_counter()
    deadline = start + duration
    frame_count = 0
    none_count = 0
    exception_count = 0
    first_shape = None
    preview = None
    interval = 1.0 / fps
    while time.perf_counter() < deadline:
        iteration_start = time.perf_counter()
        try:
            frame = capture()
        except Exception:
            exception_count += 1
            print("Capture test exception; traceback follows:")
            traceback.print_exc()
            frame = None
        if frame is None:
            none_count += 1
        else:
            frame = np.asarray(frame)
            if first_shape is None:
                first_shape = tuple(frame.shape)
                preview = frame.copy()
            frame_count += 1
        delay = interval - (time.perf_counter() - iteration_start)
        if delay > 0:
            time.sleep(min(delay, max(0.0, deadline - time.perf_counter())))
    elapsed = time.perf_counter() - start
    achieved_fps = frame_count / elapsed if elapsed else 0.0
    print(f"Frames captured: {frame_count}")
    print(f"None count: {none_count}")
    print(f"Capture exceptions: {exception_count}")
    print(f"Frame shape: {first_shape if first_shape is not None else 'none'}")
    print(f"Achieved FPS: {achieved_fps:.2f}")
    if preview is not None:
        if preview.ndim == 3 and preview.shape[2] >= 3:
            preview = preview[..., :3][..., ::-1]
        Image.fromarray(preview).save(preview_path)
        print(f"Preview saved: {Path(preview_path).resolve()}")
    else:
        print("No preview saved: capture returned no frames.")
    return {
        "frames": frame_count,
        "none": none_count,
        "exceptions": exception_count,
        "shape": first_shape,
        "fps": achieved_fps,
        "preview": Path(preview_path) if preview is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_sekiro")
    parser.add_argument("--config", default=None)
    parser.add_argument("--test-capture", action="store_true",
                        help="Capture for 3 seconds, report results, and save preview.png")
    parser.add_argument("--preview", default="preview.png")
    args = parser.parse_args()
    config = load_config(args.config)
    fps = int(config["record"]["fps"])
    width, height = map(int, config["record"]["frame_size"])
    capture_config = config.setdefault("capture", {})
    monitor_index = int(capture_config.setdefault("monitor_index", 1))
    capture_device = ScreenCapture(fps=fps, monitor_index=monitor_index)

    if args.test_capture:
        try:
            run_capture_test(capture_device.capture, duration=3.0, preview_path=args.preview, fps=fps)
        finally:
            capture_device.close()
        return

    from pynput import keyboard
    import pygame

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        capture_device.close()
        raise RuntimeError("No controller found.")
    controller = pygame.joystick.Joystick(0)
    controller.init()
    controller_name = controller.get_name()
    print(f"Controller: {controller_name}")
    input_tracker = ControllerInputTracker(controller_name)

    root = Path(args.data_dir)
    commands: queue.Queue[str] = queue.Queue()
    state = {
        "active": False,
        "frames": [],
        "actions": [],
        "start": 0.0,
        "dir": None,
        "outcome": None,
    }

    def start_attempt():
        if state["active"]:
            print("Attempt already active.")
            return
        state["dir"] = next_session(root)
        state["frames"], state["actions"] = [], []
        state["start"] = time.perf_counter()
        input_tracker.begin(state["start"], controller_input_state(controller))
        state["controller_warning"] = False
        state["active"] = True
        state["outcome"] = None
        print(f"Attempt started: {state['dir']}")

    def end_attempt(outcome: str):
        if not state["active"]:
            return
        state["outcome"] = outcome
        state["active"] = False
        input_meta = input_tracker.metadata(time.perf_counter())
        if input_tracker.event_count == 0:
            print(
                "WARNING: NO CONTROLLER INPUT EVENTS WERE READ during this attempt. "
                "Check the controller connection and button_probe.py."
            )
        meta = {
            "boss": "isshin",
            "outcome": outcome,
            "duration_s": round(time.perf_counter() - state["start"], 3),
            "fps": fps,
            "frame_size": [width, height],
            "save_name": config["record"]["save_name"],
            "source": "human",
            **input_meta,
        }
        session_dir = state["dir"]
        if save_attempt_if_nonempty(session_dir, state["frames"], state["actions"], meta, config):
            print(f"Saved {len(state['frames'])} frames: {session_dir}")
        state["dir"] = None

    def discard():
        if state["active"]:
            state["active"] = False
            state["frames"], state["actions"] = [], []
            state["dir"] = None
            print("Attempt discarded; no session folder was created.")

    def on_press(key):
        try:
            name = key.name
        except AttributeError:
            name = None
        if name == "f6":
            commands.put("start")
        elif name == "f7":
            commands.put("win")
        elif name == "f8":
            commands.put("loss")
        elif name == "f9":
            commands.put("discard")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    print("F6 start | F7 win | F8 loss | F9 discard | Ctrl+C exit")
    clock = pygame.time.Clock()
    last_status = time.perf_counter()
    frames_since_status = 0
    none_since_status = 0
    try:
        while True:
            pygame.event.pump()
            while True:
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    break
                if command == "start":
                    start_attempt()
                elif command in {"win", "loss"}:
                    end_attempt(command)
                elif command == "discard":
                    discard()

            try:
                captured = capture_device.capture()
                if captured is None:
                    none_since_status += 1
                else:
                    frames_since_status += 1
                    frame = resize_frame(captured, width, height)
                    if state["active"]:
                        sample_state = controller_input_state(controller)
                        input_tracker.observe(time.perf_counter(), time.time(), sample_state)
                        raw = {
                            "buttons": list(sample_state["buttons"]),
                            "axes": list(sample_state["axes"]),
                            "hat": sample_state["hats"][0] if sample_state["hats"] else (0, 0),
                            "timestamp": time.time(),
                        }
                        state["frames"].append(frame)
                        state["actions"].append(raw)
            except Exception:
                print("Screen capture failed; traceback follows:")
                traceback.print_exc()

            now = time.perf_counter()
            if now - last_status >= 1.0:
                interval_elapsed = now - last_status
                if frames_since_status == 0:
                    print(
                        f"WARNING: no screen frame captured during the last second "
                        f"({none_since_status} None reads)."
                    )
                if state["active"]:
                    elapsed = max(now - state["start"], 1e-9)
                    achieved_fps = len(state["frames"]) / elapsed
                    print(
                        f"Frames captured so far: {len(state['frames'])} | "
                        f"achieved FPS: {achieved_fps:.2f}"
                    )
                    if (not state["controller_warning"]
                            and input_tracker.seconds_since_input(now) >= 20.0):
                        print(
                            "WARNING: no controller input has been seen for 20 seconds; "
                            "controller actions may not be recording."
                        )
                        state["controller_warning"] = True
                last_status = now
                frames_since_status = 0
                none_since_status = 0
            clock.tick(fps)
    except KeyboardInterrupt:
        print("\nClean exit.")
    finally:
        if state["active"]:
            if state["frames"]:
                end_attempt("loss")
            else:
                end_attempt("loss")
        listener.stop()
        capture_device.close()
        pygame.quit()


if __name__ == "__main__":
    main()
