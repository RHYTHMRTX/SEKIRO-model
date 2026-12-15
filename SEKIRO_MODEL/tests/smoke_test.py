from __future__ import annotations

import json
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sekiro_common import (
    SekiroDataset, SmallCNN, active_outputs, load_config, pos_weight_from_targets,
    filter_excluded_sessions, load_sakura_events, save_session,
)
from train import session_split
from play import ActionRateLimiter, apply_smoothing, send_actions, run_loop
from record import ControllerInputTracker
from analyze_data import count_press_events, session_is_suspect
from reward_detector import RewardDetector, score_sequence
from reward_detector import PerilousDetector, perilous_window_mask
import evaluate
from rl_env import SekiroRLEnv
from rl_finetune import PPOActorCritic, ppo_update


def make_session(root: Path, name: str, frames: int = 12) -> Path:
    session = root / name
    images = np.random.default_rng(123).integers(0, 255, (frames, 90, 160, 3), dtype=np.uint8)
    config = load_config()
    names = active_outputs(config)
    actions = []
    for i in range(frames):
        raw = {"buttons": [i % 2 == 0 and j == 4 for j in range(12)],
               "axes": [0.8 if i % 3 == 0 else 0.0, 0.0, 0.0, 0.0, -1.0, -1.0],
               "hat": (0, 0)}
        actions.append(raw)
    meta = {"boss": "isshin", "outcome": "win", "duration_s": frames / 30,
            "fps": 30, "frame_size": [160, 90], "save_name": "isshin", "source": "human"}
    save_session(session, images, actions, meta, config)
    return session


def test_all() -> None:
    config = load_config()
    names = active_outputs(config)
    assert len(names) == 10 and names[-1] == "sakura_dance"
    assert not any(name.startswith("unused") for name in names)
    forbidden = ("blas" + "phem", "place" + "holder")
    for path in ROOT.rglob("*"):
        if (path.is_file() and ".venv" not in path.parts
                and "__pycache__" not in path.parts
                and path.suffix in {".py", ".json", ".yaml", ".md"}):
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            assert not any(word in text for word in forbidden), f"Forbidden word in {path}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_session(tmp, "session_001")
        make_session(tmp, "session_002")
        frames, outputs, meta = __import__("sekiro_common").load_session(tmp / "session_001")
        assert len(frames) == 12 and outputs.shape == (12, 10)
        train_names, val_names = session_split(sorted(tmp.glob("session_*")), seed=42)
        assert set(train_names).isdisjoint(val_names)
        assert [path.name for path in filter_excluded_sessions(
            sorted(tmp.glob("session_*")), dict(config, exclude_sessions=["session_002"])
        )] == ["session_001"]

        dataset = SekiroDataset([tmp], config)
        frame, target = dataset[0]
        assert frame.shape == (12, 90, 160)
        assert target.shape == (10,)

        targets = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
        weights = pos_weight_from_targets(targets)
        assert torch.allclose(weights, torch.tensor([0.5, 0.5, 1.0]))

        for use_prev in (False, True):
            model = SmallCNN(len(names), 4, use_prev)
            logits = model(torch.randn(2, 12, 90, 160),
                           torch.zeros(2, len(names)) if use_prev else None)
            assert logits.shape == (2, len(names))

        out = tmp / "checkpoints"
        out.mkdir()
        model = SmallCNN(len(names), 4, False)
        checkpoint = {"model": model.state_dict(), "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
                      "epoch": 0, "best_loss": 1.0,
                      "split": {"train": ["train_one"], "val": ["val_one"]},
                      "seed": 42, "config": config, "active_outputs": names,
                      "frame_stack": 4, "use_prev_action": False}
        torch.save(checkpoint, out / "best.pt")
        saved = torch.load(out / "best.pt", weights_only=False)
        assert saved["split"]["train"] == ["train_one"]
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(2):
            optimizer.zero_grad()
            logits = model(torch.randn(2, 12, 90, 160))
            loss = loss_fn(logits, torch.zeros(2, len(names)))
            loss.backward()
            optimizer.step()
        torch.save({"model": model.state_dict(), "split": saved["split"], "seed": 42,
                    "config": config, "active_outputs": names, "epoch": 1,
                    "frame_stack": 4, "use_prev_action": False}, out / "best.pt")
        assert (out / "best.pt").exists()

        y_true = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
        y_score = np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.8]])
        threshold, f1 = evaluate.optimal_threshold(y_true[:, 0], y_score[:, 0])
        assert 0.05 <= threshold <= 0.95
        threshold_path = tmp / "thresholds.json"
        threshold_path.write_text(json.dumps({name: {"threshold": 0.5} for name in names}))
        assert json.loads(threshold_path.read_text())["jump"]["threshold"] == 0.5

        released = {"count": 0}
        class MockController:
            def release_all(self): released["count"] += 1
            def set(self, name, on): assert name not in {"unused", "lock_on", "prosthetic_tool"}
        controller = MockController()
        previous = np.zeros(len(names))
        held_vector = np.zeros(len(names))
        held_vector[names.index("dodge_run")] = 0.9
        held_vector[names.index("attack_thrust")] = 0.9
        held = apply_smoothing(previous, held_vector, set(), names)
        for _ in range(10):
            held = apply_smoothing(held, held_vector, set(), names)
            send_actions(controller, held, names, {}, False)
        assert held[names.index("dodge_run")] >= 0.5
        assert held[names.index("attack_thrust")] >= 0.5

        send_actions(controller, np.ones(len(names)), names, {}, True)
        stop = threading.Event()
        def capture(): return np.zeros((90, 160, 3), dtype=np.uint8)
        def preprocess(frame): return torch.zeros(1, 12, 90, 160)
        def infer(tensor):
            stop.set()
            return torch.zeros(1, len(names))
        run_loop(stop, capture, preprocess, infer, controller, {}, names, fps=30)
        assert released["count"] >= 1

        try:
            exc_stop = threading.Event()
            def explode(tensor):
                exc_stop.set()
                raise RuntimeError("synthetic")
            run_loop(exc_stop, capture, preprocess, explode, controller, {}, names, fps=30)
        except RuntimeError:
            pass
        assert released["count"] >= 2
        import analyze_data
        original_argv = sys.argv
        original_load_config = analyze_data.load_config
        report_path = tmp / "session_report.md"
        report_config = dict(config, exclude_sessions=["session_002"])
        analyze_data.load_config = lambda _path=None: report_config
        try:
            sys.argv = ["analyze_data.py", str(tmp), "--output", str(report_path)]
            analyze_data.main()
        finally:
            sys.argv = original_argv
            analyze_data.load_config = original_load_config
        report = report_path.read_text(encoding="utf-8")
        assert "## Per-session activity" in report
        assert "| session_001 |" in report and "| session_002 |" not in report
        assert "SUSPECT" in report

        dagger = tmp / "data_dagger" / "session_001"
        make_session(tmp / "data_dagger", "session_001")
        dagger_frames, dagger_outputs, dagger_meta = __import__("sekiro_common").load_session(dagger)
        assert dagger_meta["outcome"] == "win" and len(dagger_frames) == 12

        frame = np.full((100, 100, 3), 128, dtype=np.uint8)
        rois = {name: [10, 10, 20, 20] for name in
                ("player_vitality", "player_posture", "boss_vitality", "boss_posture")}
        detector = RewardDetector(rois, config)
        values = detector.detect(frame)
        assert set(values) == {"player_vitality", "player_posture", "boss_vitality", "boss_posture", "death_screen"}
        states = [
            {"player_vitality": 100, "boss_vitality": 100, "boss_posture": 100, "boss_defeated": False, "final_death": False},
            {"player_vitality": 90, "boss_vitality": 99, "boss_posture": 70, "boss_defeated": False, "final_death": False},
            {"player_vitality": 90, "boss_vitality": 0, "boss_posture": 0, "boss_defeated": True, "final_death": False},
        ]
        score = score_sequence(states, fps=1.0, config=config["reward"])
        assert abs(score - 9.97) < 0.2


def test_rl_environment_mock() -> None:
    config = load_config()
    names = active_outputs(config)
    class MockController:
        def __init__(self):
            self.set_calls = []
            self.releases = 0
        def set(self, name, on):
            assert name in names
            assert not name.startswith("unused")
            assert name not in {"lock_on", "prosthetic_tool"}
            self.set_calls.append((name, on))
        def release_all(self):
            self.releases += 1

    class MockDetector:
        def __init__(self):
            self.states = [
                {"player_vitality": 100.0, "player_posture": 10.0, "boss_vitality": 100.0,
                 "boss_posture": 50.0, "death_screen": False},
                {"player_vitality": 100.0, "player_posture": 10.0, "boss_vitality": 100.0,
                 "boss_posture": 50.0, "death_screen": False},
                {"player_vitality": 90.0, "player_posture": 10.0, "boss_vitality": 99.0,
                 "boss_posture": 50.0, "death_screen": False},
                {"player_vitality": 90.0, "player_posture": 10.0, "boss_vitality": 0.0,
                 "boss_posture": 0.0, "death_screen": False},
            ]
        def bars_detected(self, frame):
            return True
        def detect(self, frame):
            return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    with tempfile.TemporaryDirectory() as temp_dir:
        controller = MockController()
        env = SekiroRLEnv(
            data_dir=Path(temp_dir) / "data_rl",
            config=config,
            capture=lambda: np.full((90, 160, 3), 80, dtype=np.uint8),
            controller=controller,
            detector=MockDetector(),
            wait_for_start=False,
            keyboard_listener=False,
        )
        observation, _ = env.reset()
        assert observation.shape == (12, 90, 160)
        idle = np.zeros(len(names), dtype=np.float32)
        observation, idle_reward, terminated, _, _ = env.step(idle)
        assert idle_reward <= 0.0 and not terminated

        attack = np.zeros(len(names), dtype=np.float32)
        attack[names.index("attack_thrust")] = 1.0
        observation, hit_reward, terminated, _, hit_info = env.step(attack)
        assert hit_reward < 0.0 and hit_info["damage_taken"] == 10.0 and not terminated
        observation, victory_reward, terminated, _, win_info = env.step(attack)
        assert terminated and win_info["outcome"] == "win"
        assert victory_reward == config["rl"]["reward_clip"]
        session = next((Path(temp_dir) / "data_rl").glob("session_*"))
        frames, outputs, meta = __import__("sekiro_common").load_session(session)
        assert len(frames) == len(outputs) == 3
        assert meta["outcome"] == "win" and "total_reward" in meta
        assert (session / "rewards_000000.npz").exists()
        assert controller.releases > 0
        env.close()

        stop_event = threading.Event()
        stop_controller = MockController()
        stop_env = SekiroRLEnv(
            data_dir=Path(temp_dir) / "stopped",
            config=config,
            capture=lambda: np.zeros((90, 160, 3), dtype=np.uint8),
            controller=stop_controller,
            detector=MockDetector(),
            stop_event=stop_event,
            wait_for_start=False,
            keyboard_listener=False,
        )
        stop_env.reset()
        stop_event.set()
        stop_env.step(attack)
        assert not stop_controller.set_calls
        stop_env.close()

    policy = SmallCNN(len(names), 4, False)
    agent = PPOActorCritic(policy, len(names), False)
    reference = SmallCNN(len(names), 4, False)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-5)
    observations = np.zeros((2, 12, 90, 160), dtype=np.float32)
    previous_actions = np.zeros((2, len(names)), dtype=np.float32)
    actions = np.zeros((2, len(names)), dtype=np.float32)
    with torch.no_grad():
        logits = agent(torch.from_numpy(observations), torch.from_numpy(previous_actions))[0]
        old_logps = torch.distributions.Bernoulli(logits=logits).log_prob(
            torch.from_numpy(actions)).sum(dim=-1).numpy()
    rl_config = dict(config["rl"], ppo_epochs=1, minibatch_size=2)
    metrics = ppo_update(agent, reference, optimizer, observations, previous_actions, actions,
                         old_logps, np.array([1.0, 0.0], dtype=np.float32),
                         np.array([1.0, -1.0], dtype=np.float32), rl_config)
    assert np.isfinite(metrics["loss"]) and np.isfinite(metrics["bc_kl"])


def test_perilous_detector_synthetic() -> None:
    config = load_config()
    config["training"].update({"frame_stack": 1, "frame_stride": 1, "trim_loss_tail_seconds": 0.0})
    config["perilous"] = {
        "roi": [2, 2, 8, 8], "color_order": "BGR", "red_min": 150,
        "green_max": 120, "blue_max": 140, "red_green_delta": 40,
        "min_red_fraction": 0.025,
    }
    detector = PerilousDetector(config["perilous"])
    frames = np.zeros((12, 16, 16, 3), dtype=np.uint8)
    frames[2:4, 2:10, 2:10, 2] = 220
    frames[8, 2:10, 2:10, 2] = 220
    mask, events = perilous_window_mask(frames, detector, fps=2)
    assert events == [2, 8]
    assert np.flatnonzero(mask).tolist() == [1, 2, 3, 4, 7, 8, 9, 10]
    assert not detector.detect_perilous(np.zeros((16, 16, 3), dtype=np.uint8))

    with tempfile.TemporaryDirectory() as temp_dir:
        session_frames = frames.copy()
        actions = [{"buttons": [0] * 12, "axes": [0, 0, 0, 0, -1, -1], "hat": (0, 0)}
                   for _ in range(len(frames))]
        save_session(
            Path(temp_dir) / "session_001", session_frames, actions,
            {"outcome": "win", "fps": 2, "frame_size": [16, 16]},
            config,
        )
        dataset = SekiroDataset(
            [temp_dir], config, train=False,
            cue_detector=detector.detect_perilous, perilous_weight=3.0, return_weights=True,
        )
        weights = [dataset.samples[index][2] for index in range(len(dataset))]
        assert weights == [1.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 1.0]
    print("Synthetic perilous detector: cues=[2, 8], weighted_frames=8/12, window_weight=3.0")


def test_sakura_combo_and_atomic_play() -> None:
    config = load_config()
    names = active_outputs(config)
    assert len(names) == 10
    base_names = [name for name in names if name != "sakura_dance"]
    outputs = np.zeros((8, len(base_names)), dtype=np.float32)
    deflect_index = base_names.index("deflect")
    attack_index = base_names.index("attack_thrust")
    outputs[1:6, deflect_index] = 1.0
    outputs[3:5, attack_index] = 1.0
    derived, events = __import__("sekiro_common").derive_sakura_dance(
        outputs, base_names, combo_window_frames=2
    )
    dance_index = names.index("sakura_dance")
    assert events == [{
        "start_frame": 3,
        "end_frame": 4,
        "hold_frames": 2,
        "deflect_press_frame": 1,
        "attack_press_frame": 3,
        "delay_frames": 2,
    }]
    assert derived[3, dance_index] == 1 and derived[4, dance_index] == 1
    assert derived[3, deflect_index] == derived[3, attack_index] == 0
    assert derived[4, deflect_index] == derived[4, attack_index] == 0
    assert derived[1, deflect_index] == 1
    with tempfile.TemporaryDirectory() as temp_dir:
        config["combo_window_frames"] = 2
        raw_actions = []
        for frame_index in range(8):
            buttons = [0] * 12
            buttons[4] = int(1 <= frame_index <= 5)
            buttons[5] = int(3 <= frame_index <= 4)
            raw_actions.append({"buttons": buttons, "axes": [0, 0, 0, 0, -1, -1], "hat": (0, 0)})
        session = Path(temp_dir) / "session_001"
        save_session(
            session, np.zeros((8, 8, 8, 3), dtype=np.uint8), raw_actions,
            {"outcome": "win", "fps": 30, "frame_size": [8, 8]}, config,
        )
        loaded_frames, loaded_outputs, _ = __import__("sekiro_common").load_session(session, config)
        assert loaded_outputs.shape == (8, 10)
        assert loaded_outputs[3, names.index("sakura_dance")] == 1.0
        assert load_sakura_events(session, config) == events

    calls = []
    class AtomicController:
        def release_all(self):
            calls.append(("release",))
        def set_actions(self, actions):
            calls.append(("update", dict(actions)))

    action = np.zeros(len(names), dtype=np.float32)
    action[dance_index] = 1.0
    send_actions(AtomicController(), action, names, {"sakura_dance": {"threshold": 0.5}})
    updates = [item[1] for item in calls if item[0] == "update"]
    assert len(updates) == 1
    assert updates[0]["sakura_dance"] and updates[0]["deflect"] and updates[0]["attack_thrust"]
    assert not any(item[0] == "release" for item in calls)

    calls.clear()
    limiter = ActionRateLimiter(1)
    zero = np.zeros(len(names), dtype=np.float32)
    jump_index = names.index("jump")
    saturated = zero.copy()
    saturated[jump_index] = 0.9
    limiter.apply(zero, saturated, names, {}, 0.0)
    pulse_inputs = np.zeros((5, len(base_names)), dtype=np.float32)
    pulse_inputs[1:5, deflect_index] = 1.0
    pulse_inputs[2:5, attack_index] = 1.0
    pulse_outputs, pulse_events = __import__("sekiro_common").derive_sakura_dance(
        pulse_inputs, base_names, combo_window_frames=4
    )
    assert len(pulse_events) == 1 and pulse_events[0]["hold_frames"] == 3
    previous = zero.copy()
    for frame_index in range(1, 5):
        smoothed = apply_smoothing(previous, pulse_outputs[frame_index], set(), names)
        limited = limiter.apply(previous, smoothed, names, {}, 0.1 + frame_index / 30)
        if limited[dance_index] >= 0.5:
            send_actions(AtomicController(), limited, names, {})
            update = [item[1] for item in calls if item[0] == "update"][-1]
            assert update["deflect"] and update["attack_thrust"]
        previous = limited
    dance_updates = [
        item[1] for item in calls
        if item[0] == "update" and item[1].get("sakura_dance", False)
    ]
    assert len(dance_updates) == 3
    assert all(update["deflect"] and update["attack_thrust"] for update in dance_updates)
    assert not any(item[0] == "release" for item in calls)
    print("Sakura combo: 10 outputs; L1@1 + R1@2, delay=1 frame, held=3 frames; smoothing/rate-limit preserved 3 atomic LB+RB updates")


def test_controller_input_tracking() -> None:
    tracker = ControllerInputTracker("Mock Controller")
    neutral = {"buttons": (False, False), "axes": (0.0,), "hats": ((0, 0),)}
    pressed = {"buttons": (True, False), "axes": (0.0,), "hats": ((0, 0),)}
    tracker.begin(10.0, neutral)
    assert not tracker.observe(11.0, 1700000000.0, neutral)
    assert tracker.event_count == 0
    assert tracker.observe(12.0, 1700000001.0, pressed)
    assert tracker.seconds_since_input(13.0) == 1.0
    metadata = tracker.metadata(13.0)
    assert metadata["controller_name"] == "Mock Controller"
    assert metadata["controller_input_events"] == 1
    assert metadata["last_controller_input_s"] == 2.0
    assert metadata["last_controller_input_at"] is not None


def test_session_event_counts() -> None:
    outputs = np.asarray([
        [0, 1],
        [1, 1],
        [1, 0],
        [0, 0],
        [1, 0],
    ], dtype=np.float32)
    assert count_press_events(outputs).tolist() == [2, 1]
    assert not session_is_suspect(0.80, 20)
    assert session_is_suspect(0.8001, 20)
    assert session_is_suspect(0.0, 19)


if __name__ == "__main__":
    test_all()
    test_rl_environment_mock()
    test_perilous_detector_synthetic()
    test_sakura_combo_and_atomic_play()
    test_controller_input_tracking()
    test_session_event_counts()
    print("PASS")
