from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from reward_detector import RewardDetector
from sekiro_common import active_outputs, load_config


class SekiroRLEnv:
    """Gym-style manual-reset environment for one Isshin fight episode."""

    def __init__(
        self,
        data_dir: str | Path = "data_rl",
        config: dict | None = None,
        capture=None,
        controller=None,
        detector=None,
        stop_event: threading.Event | None = None,
        start_event: threading.Event | None = None,
        wait_for_start: bool = True,
        keyboard_listener: bool = True,
    ):
        self.config = config or load_config()
        self.rl_config = self.config.setdefault("rl", {})
        self.rl_config.setdefault("reward_clip", 10.0)
        self.rl_config.setdefault("boss_defeat_threshold", 1.0)
        self.rl_config.setdefault("vitality_hit_threshold", 1.0)
        self.rl_config.setdefault("posture_break_drop", 20.0)
        self.names = active_outputs(self.config)
        self.disabled = set(self.config.get("disabled_actions", []))
        if any(name.startswith("unused") or name in {"lock_on", "prosthetic_tool"} for name in self.names):
            raise ValueError("Active model outputs contain a disabled controller label")

        self.data_dir = Path(data_dir)
        self.stop_event = stop_event or threading.Event()
        self.start_event = start_event or threading.Event()
        self.wait_for_start = wait_for_start
        self.controller = controller
        self._capture_close = lambda: None
        if capture is None:
            from play import create_screen_capture
            self.capture, self._capture_close = create_screen_capture(self.config)
        else:
            self.capture = capture
        if self.controller is None:
            from play import VirtualController
            self.controller = VirtualController()

        self.detector = detector or RewardDetector(self.config.get("reward_rois", {}), self.config)
        self.frame_stack = int(self.config["training"]["frame_stack"])
        self.frame_stride = int(self.config["training"]["frame_stride"])
        if self.frame_stack < 1 or self.frame_stride < 1:
            raise ValueError("frame_stack and frame_stride must be positive integers")
        self.fps = float(self.config["play"]["fps"])
        self.frame_size = tuple(map(int, self.config["record"]["frame_size"]))
        self.observation_space = {
            "shape": (self.frame_stack * 3, self.frame_size[1], self.frame_size[0]),
            "dtype": "float32",
            "range": [0.0, 1.0],
        }
        self.action_space = {"shape": (len(self.names),), "dtype": "binary"}
        self._frames: list[np.ndarray] = []
        self._previous_action = np.zeros(len(self.names), dtype=np.float32)
        self._previous_metrics = None
        self._last_step_time = None
        self._death_started = None
        self._done = True
        self._episode_saved = False
        self._episode_started = False
        self._episode_frames: list[np.ndarray] = []
        self._episode_actions: list[np.ndarray] = []
        self._episode_rewards: list[float] = []
        self.total_reward = 0.0
        self.damage_taken = 0.0
        self._current_frame = None
        self._listener = None
        if keyboard_listener:
            from play import start_rl_hotkeys
            self._listener = start_rl_hotkeys(self.stop_event, self.start_event, self.controller)
        print(f"RL active outputs ({len(self.names)}): {self.names}")

    def _bars_detected(self, frame: np.ndarray) -> bool:
        checker = getattr(self.detector, "bars_detected", None)
        if checker is not None:
            return bool(checker(frame))
        return True

    def _observe(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("Screen capture must return an HxWx3 image")
        frame = np.asarray(frame[..., :3], dtype=np.uint8)
        self._current_frame = frame
        self._frames.append(frame)
        buffer_length = (self.frame_stack - 1) * self.frame_stride + 1
        if len(self._frames) > buffer_length:
            del self._frames[:-buffer_length]
        while len(self._frames) < buffer_length:
            self._frames.insert(0, frame)
        stacked = np.concatenate(self._frames[::self.frame_stride], axis=2)
        return np.transpose(stacked, (2, 0, 1)).astype(np.float32) / 255.0

    def _apply_action(self, action: np.ndarray) -> bool:
        if self.controller is None:
            raise RuntimeError("Virtual controller is not initialized")
        requested: dict[str, bool] = {}
        for index, name in enumerate(self.names):
            if self.stop_event.is_set():
                return False
            if name in self.disabled or name.startswith("unused") or name in {"lock_on", "prosthetic_tool"}:
                raise RuntimeError(f"Refusing disabled action: {name}")
            requested[name] = bool(action[index])
        if requested.get("sakura_dance", False):
            requested["deflect"] = True
            requested["attack_thrust"] = True
        if self.stop_event.is_set():
            return False
        if hasattr(self.controller, "set_actions"):
            self.controller.set_actions(requested)
        else:
            for name, pressed in requested.items():
                if self.stop_event.is_set():
                    return False
                self.controller.set(name, pressed)
        return not self.stop_event.is_set()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.stop_event.is_set():
            raise KeyboardInterrupt("F10 kill-switch is active")
        if self._episode_started and not self._done:
            raise RuntimeError("Cannot reset before the current episode has ended")
        if self.wait_for_start:
            print("Episode reset is manual. Press F6 in the game to begin; F10 stops.")
            self.start_event.clear()
            while not self.start_event.wait(0.2):
                if self.stop_event.is_set():
                    raise KeyboardInterrupt("F10 kill-switch is active")
        frame = self.capture()
        observation = self._observe(frame)
        self._previous_action = np.zeros(len(self.names), dtype=np.float32)
        initial_metrics = self.detector.detect(frame)
        self._previous_metrics = initial_metrics if self._bars_detected(frame) else None
        self._last_step_time = time.perf_counter()
        self._death_started = None
        self._done = False
        self._episode_saved = False
        self._episode_started = True
        self._episode_frames = []
        self._episode_actions = []
        self._episode_rewards = []
        self.total_reward = 0.0
        self.damage_taken = 0.0
        return observation, {"bars_detected": self._previous_metrics is not None, "seed": seed}

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping or after an episode ends")
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_array.shape != (len(self.names),):
            raise ValueError(f"Expected {len(self.names)} binary actions, got {action_array.shape}")
        action_array = (action_array >= 0.5).astype(np.int8)
        started = time.perf_counter()
        try:
            updated = self._apply_action(action_array)
            remaining = (1.0 / self.fps) - (time.perf_counter() - started)
            if remaining > 0 and not self.stop_event.is_set():
                self.stop_event.wait(remaining)
            if not updated or self.stop_event.is_set():
                self._done = True
                self._release_all()
                self.finish_episode("loss", interrupted=True)
                if self._current_frame is None:
                    raise RuntimeError("Episode was stopped before the first frame was captured")
                observation = self._observe(self._current_frame)
                return observation, 0.0, True, False, {
                    "stopped": True, "outcome": "loss", "damage_taken": self.damage_taken,
                    "total_reward": self.total_reward,
                }

            frame = self.capture()
            observation = self._observe(frame)
            detected = self._bars_detected(frame)
            frame_metrics = self.detector.detect(frame)
            metrics = frame_metrics if detected else None
            now = time.perf_counter()
            elapsed = max(0.0, now - (self._last_step_time or now))
            self._last_step_time = now
            reward = 0.0
            damage = 0.0
            terminated = False
            outcome = None
            reward_config = self.config["reward"]
            if frame_metrics.get("death_screen", False):
                if self._death_started is None:
                    self._death_started = now
            else:
                self._death_started = None
            death_delay = float(reward_config["resurrection_prompt_seconds"])
            count_after_prompt = bool(reward_config["count_resurrection_as_death_only_after_prompt"])
            final_death = bool(
                frame_metrics.get("death_screen", False)
                and (not count_after_prompt or now - (self._death_started or now) >= death_delay)
            )

            if detected:
                reward += float(reward_config["time_penalty_per_second"]) * elapsed
                if metrics is not None and self._previous_metrics is not None:
                    prior = self._previous_metrics
                    attack_index = self.names.index("attack_thrust") if "attack_thrust" in self.names else -1
                    deflect_index = self.names.index("deflect") if "deflect" in self.names else -1
                    attack_active = attack_index >= 0 and bool(
                        action_array[attack_index] or self._previous_action[attack_index]
                    )
                    combat_active = attack_active or (
                        deflect_index >= 0 and bool(action_array[deflect_index])
                    )
                    vitality_drop = max(0.0, float(prior["player_vitality"]) - float(metrics["player_vitality"]))
                    if vitality_drop > float(self.rl_config["vitality_hit_threshold"]):
                        damage = vitality_drop
                        reward += float(reward_config["hit_taken"])
                    boss_drop = max(0.0, float(prior["boss_vitality"]) - float(metrics["boss_vitality"]))
                    if attack_active and boss_drop > float(self.rl_config["vitality_hit_threshold"]):
                        reward += float(reward_config["boss_hit"])
                    posture_threshold = float(self.rl_config["posture_break_drop"])
                    if combat_active and prior["boss_posture"] > posture_threshold >= metrics["boss_posture"]:
                        reward += float(reward_config["posture_break"])

                if metrics is not None:
                    boss_defeated = float(metrics["boss_vitality"]) <= float(self.rl_config["boss_defeat_threshold"])
                    if boss_defeated and not final_death:
                        attack_index = self.names.index("attack_thrust") if "attack_thrust" in self.names else -1
                        attack_active = attack_index >= 0 and bool(
                            action_array[attack_index] or self._previous_action[attack_index]
                        )
                        if attack_active:
                            reward += float(reward_config["boss_defeated"])
                        terminated, outcome = True, "win"
                self._previous_metrics = metrics
            else:
                self._previous_metrics = None

            if final_death:
                reward += float(reward_config["final_death"])
                terminated, outcome = True, "loss"

            reward = float(np.clip(reward, -float(self.rl_config["reward_clip"]),
                                   float(self.rl_config["reward_clip"])))
            self.total_reward += reward
            self.damage_taken += damage
            self._previous_action = action_array.astype(np.float32)
            self._episode_frames.append(np.asarray(frame, dtype=np.uint8))
            self._episode_actions.append(action_array.copy())
            self._episode_rewards.append(reward)
            truncated = False
            if terminated:
                self._done = True
                self._release_all()
                self.finish_episode(outcome or "loss")
            return observation, reward, terminated, truncated, {
                "bars_detected": detected,
                "metrics": metrics,
                "damage_taken": damage,
                "total_damage_taken": self.damage_taken,
                "total_reward": self.total_reward,
                "outcome": outcome,
            }
        except BaseException:
            self._release_all()
            raise

    def finish_episode(self, outcome: str, interrupted: bool = False) -> Path | None:
        if self._episode_saved or not self._episode_frames:
            return None
        if outcome not in {"win", "loss"}:
            raise ValueError("Episode outcome must be 'win' or 'loss'")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        existing = [int(p.name.split("_")[-1]) for p in self.data_dir.glob("session_*")
                    if p.is_dir() and p.name.split("_")[-1].isdigit()]
        number = max(existing, default=0) + 1
        session = self.data_dir / f"session_{number:03d}"
        while session.exists():
            number += 1
            session = self.data_dir / f"session_{number:03d}"
        session.mkdir(parents=True)
        frames = np.asarray(self._episode_frames, dtype=np.uint8)
        actions = np.asarray(self._episode_actions, dtype=np.float32)
        rewards = np.asarray(self._episode_rewards, dtype=np.float32)
        np.savez_compressed(session / "frames_000000.npz", frames=frames)
        np.savez_compressed(session / "actions_000000.npz", outputs=actions)
        np.savez_compressed(session / "rewards_000000.npz", rewards=rewards)
        meta = {
            "boss": "isshin",
            "outcome": outcome,
            "duration_s": round(len(frames) / self.fps, 3),
            "fps": self.fps,
            "frame_size": [int(frames.shape[2]), int(frames.shape[1])],
            "save_name": self.config["record"]["save_name"],
            "source": "rl",
            "total_reward": float(self.total_reward),
            "damage_taken": float(self.damage_taken),
            "frame_count": len(frames),
            "interrupted": bool(interrupted),
        }
        (session / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._episode_saved = True
        return session

    def _release_all(self):
        if self.controller is not None and hasattr(self.controller, "release_all"):
            self.controller.release_all()

    def close(self):
        try:
            if self._episode_started and not self._episode_saved and self._episode_frames:
                self.finish_episode("loss", interrupted=True)
        finally:
            try:
                self._release_all()
            finally:
                if self._listener is not None:
                    self._listener.stop()
                self._capture_close()


SekiroEnv = SekiroRLEnv
