from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from reward_detector import PerilousDetector, perilous_window_mask
from sekiro_common import (
    active_outputs,
    filter_excluded_sessions,
    list_sessions,
    load_config,
    load_session,
    load_sakura_events,
)


def average_hold_lengths(mask: np.ndarray) -> tuple[float, int]:
    runs = []
    count = 0
    for value in mask:
        if value:
            count += 1
        elif count:
            runs.append(count)
            count = 0
    if count:
        runs.append(count)
    return (float(np.mean(runs)) if runs else 0.0, max(runs, default=0))


def response_to_cue(outputs: np.ndarray, names: list[str], cue_index: int, fps: float) -> str:
    response_order = ("jump", "dodge_run", "deflect", "attack_thrust")
    end = min(len(outputs), cue_index + int(round(fps)) + 1)
    for frame_index in range(cue_index, end):
        current = outputs[frame_index] >= 0.5
        previous = outputs[frame_index - 1] >= 0.5 if frame_index > 0 else np.zeros_like(current)
        newly_pressed = current & ~previous
        for action in response_order:
            if action in names and newly_pressed[names.index(action)]:
                return action
        if np.any(newly_pressed):
            return "other"
    return "no_response"


def count_press_events(outputs: np.ndarray) -> np.ndarray:
    if outputs.ndim != 2:
        raise ValueError("outputs must be a 2D frame-by-output array")
    pressed = outputs >= 0.5
    previous = np.vstack((np.zeros((1, outputs.shape[1]), dtype=bool), pressed[:-1]))
    return np.sum(pressed & ~previous, axis=0, dtype=np.int64)


def session_is_suspect(idle_fraction: float, total_press_events: int) -> bool:
    return idle_fraction > 0.80 or total_press_events < 20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dirs", nargs="+")
    parser.add_argument("--output", default="data_report.md")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    names = active_outputs(config)
    all_sessions = list_sessions(args.data_dirs)
    sessions = filter_excluded_sessions(all_sessions, config)
    total_frames = wins = losses = 0
    active_counts = np.zeros(len(names), dtype=np.int64)
    dodge_lengths = []
    attack_lengths = []
    perilous_detector = PerilousDetector(config.get("perilous", {}))
    response_categories = ("jump", "dodge_run", "deflect", "attack_thrust", "other", "no_response")
    perilous_rows = []
    all_responses = []
    sakura_events_by_session = []
    session_summary = []
    for session in sessions:
        frames, outputs, meta = load_session(session, config)
        total_frames += len(frames)
        wins += meta.get("outcome") == "win"
        losses += meta.get("outcome") == "loss"
        active_counts += outputs.sum(axis=0).astype(np.int64)
        press_events = count_press_events(outputs)
        idle_fraction = float(np.mean(~np.any(outputs >= 0.5, axis=1))) if len(outputs) else 1.0
        session_summary.append({
            "name": session.name,
            "frames": len(frames),
            "fps": float(meta.get("fps", 30)),
            "outcome": str(meta.get("outcome", "unknown")),
            "idle_fraction": idle_fraction,
            "press_events": press_events,
            "total_press_events": int(press_events.sum()),
            "suspect": session_is_suspect(idle_fraction, int(press_events.sum())),
        })
        if "dodge_run" in names:
            dodge_lengths.append(outputs[:, names.index("dodge_run")])
        if "attack_thrust" in names:
            attack_lengths.append(outputs[:, names.index("attack_thrust")])
        fps = float(meta.get("fps", 30))
        _, cue_indices = perilous_window_mask(frames, perilous_detector, fps)
        responses = [response_to_cue(outputs, names, cue_index, fps) for cue_index in cue_indices]
        all_responses.extend(responses)
        perilous_rows.append((session.name, len(cue_indices), responses))
        sakura_events = load_sakura_events(session, config)
        sakura_events_by_session.append((session.name, sakura_events))
    lines = [
        "# Sekiro Dataset Report",
        f"- Sessions: {len(sessions)}",
        f"- Frames: {total_frames}",
        f"- Minutes: {total_frames / 30 / 60:.2f}",
        f"- Wins/losses: {wins}/{losses}",
    ]
    excluded = sorted({path.name for path in all_sessions} - {path.name for path in sessions})
    if excluded:
        lines.append(f"- Excluded sessions: {', '.join(excluded)}")
    lines.append("\n## Per-session activity")
    lines.append(
        "| Session | Frames | Minutes | Outcome | Idle % | "
        + " | ".join(names)
        + " | Total presses | Flag |"
    )
    lines.append(
        "|---|---:|---:|---|---:|" + "|".join("---:" for _ in names) + "|---:|---|"
    )
    for row in session_summary:
        minutes = row["frames"] / max(row["fps"], 1e-9) / 60.0
        event_counts = " | ".join(str(int(value)) for value in row["press_events"])
        flag = "SUSPECT" if row["suspect"] else ""
        lines.append(
            f"| {row['name']} | {row['frames']} | {minutes:.2f} | {row['outcome']} | "
            f"{row['idle_fraction']:.2%} | {event_counts} | {row['total_press_events']} | {flag} |"
        )
    all_outputs = np.concatenate([load_session(s, config)[1] for s in sessions], axis=0) if sessions else np.empty((0, len(names)))
    idle = float(np.mean(~np.any(all_outputs, axis=1))) if len(all_outputs) else 0.0
    lines.append(f"- Idle: {idle:.2%}")
    lines.append("\n| Output | Presses | % |")
    lines.append("|---|---:|---:|")
    for i, name in enumerate(names):
        count = int(active_counts[i])
        pct = count / total_frames if total_frames else 0.0
        flag = " **<1%**" if pct < 0.01 else ""
        lines.append(f"| {name} | {count} | {pct:.2%}{flag} |")
    for label, arrays in (("dodge_run", dodge_lengths), ("attack_thrust", attack_lengths)):
        mask = np.concatenate([np.asarray(a).reshape(-1) for a in arrays]) if arrays else np.array([])
        avg, maximum = average_hold_lengths(mask > 0)
        lines.append(f"- {label} hold: average {avg:.2f} frames, max {maximum}")
    lines.append("\n## Perilous-attack responses")
    lines.append(
        "A cue is a rising edge of the red detector; the response is the first newly "
        "pressed action within 1 second. `no_response` means no new action was pressed."
    )
    headers = ("Session", "Events", *response_categories, "Consistency")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for session_name, event_count, responses in perilous_rows:
        counts = {category: responses.count(category) for category in response_categories}
        percentages = [
            f"{100 * counts[category] / event_count:.1f}%" if event_count else "N/A"
            for category in response_categories
        ]
        inconsistent = "INCONSISTENT" if len(set(responses)) > 1 else (
            "consistent" if responses else "N/A"
        )
        lines.append(
            f"| {session_name} | {event_count} | " + " | ".join(percentages)
            + f" | {inconsistent} |"
        )
    if all_responses:
        total = len(all_responses)
        lines.append(
            "\nOverall: "
            + ", ".join(
                f"{category} {100 * all_responses.count(category) / total:.1f}%"
                for category in response_categories
            )
        )
        lines.append(
            "Overall response consistency: "
            + ("INCONSISTENT" if len(set(all_responses)) > 1 else "consistent")
        )
    else:
        lines.append("\nNo perilous events detected; percentages are unavailable.")
    lines.append("\n## Sakura Dance events")
    lines.append(f"Combo window: {int(config.get('combo_window_frames', 4))} frames.")
    lines.append("| Session | Events | Avg hold (frames) | L1/R1 delay min (frames) | avg | max |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    all_sakura_events = []
    for session_name, events in sakura_events_by_session:
        all_sakura_events.extend(events)
        delays = [event["delay_frames"] for event in events]
        avg_hold = float(np.mean([event["hold_frames"] for event in events])) if events else 0.0
        delay_min = min(delays) if delays else "N/A"
        delay_avg = f"{np.mean(delays):.2f}" if delays else "N/A"
        delay_max = max(delays) if delays else "N/A"
        lines.append(
            f"| {session_name} | {len(events)} | {avg_hold:.2f} | "
            f"{delay_min} | {delay_avg} | {delay_max} |"
        )
    if all_sakura_events:
        lines.append("\n### Per-event press timing")
        lines.append("| Session | Event | Start | End | Hold | L1 press | R1 press | Delay (frames) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        event_index = 0
        for session_name, events in sakura_events_by_session:
            for session_event_index, event in enumerate(events, start=1):
                event_index += 1
                lines.append(
                    f"| {session_name} | {session_event_index} | {event['start_frame']} | "
                    f"{event['end_frame']} | {event['hold_frames']} | "
                    f"{event['deflect_press_frame']} | {event['attack_press_frame']} | "
                    f"{event['delay_frames']} |"
                )
    else:
        lines.append("\nNo Sakura Dance events detected.")
    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
