(The code mostly works fine , Unfortunately my Laptop is very weak so my data was mostly faulty and was unable to even read my controller inputs most of the time , i had to turn down the screen resolution to very low ,{800 X 600}. You can train the data on colab as well , but mine wasnt even able to get valid data , there were few errors i had to face due to weak specifications of my laptop,

             BUT WHOEVER BORROWS THIS FREE MODEL/CODE AND ACTUALLY BUILDS A BOT THAT BEAT ISSHIN PLS EMAIL ME AND SHOW THE FOOTAGE ,
            I WASNT ABLE TO DO THIS BUT IF YOU ARE ABLE TO DO THIS PLS SHOW ME ALSO THAT YOU HAVE SUCCEEDED
               I HOPE U MAY SUCCEED IN CREATING THE MODEL :)

)

# Sekiro Isshin Behavior-Cloning Pipeline

A research/learning pipeline for behavior cloning in the single-player Sword
Saint Isshin duel: record controller input and screen frames, inspect sessions,
train/evaluate a policy, play predictions, and collect DAgger demonstrations.

## Status

The pipeline is implemented and covered by synthetic/mocked smoke tests. It has
not been trained on a full real dataset; there is no claim that the agent can
beat the boss. Live play has not been validated on real hardware. Reward and
perilous-attack detection require calibration. RL fine-tuning is optional and
has only mocked-environment coverage.

```text
controller + screen -> record.py -> data_sekiro/
                                  -> analyze_data.py
data_sekiro/ -> train.py (session-level split) -> run checkpoint
             -> evaluate.py -> thresholds / per-output metrics
checkpoint -> play.py -> play_and_record.py (DAgger) -> data_dagger/
checkpoint + calibrated reward detector -> rl_env.py -> rl_finetune.py (optional)
```

## Setup and commands

Run commands from the project directory. Install `requirements.txt` for local
capture/playback, or `requirements_colab.txt` in a Colab runtime. Keep datasets,
checkpoints, screenshots, and generated reports outside version control.

```powershell
python button_probe.py
python record.py --data-dir data_sekiro
python record.py --test-capture
python analyze_data.py data_sekiro --output data_report.md
python train.py --data-dir data_sekiro --runs-dir models
python evaluate.py --checkpoint models/run_001/best.pt
python fetch_model.py --list --drive-runs-dir models
python play.py --run run_001 --dry-run
python play_and_record.py --run run_001 --data-dir data_dagger --dry-run
python reward_detector.py --image screenshot.png --debug --output reward_debug.png
python rl_finetune.py --checkpoint models/run_001/best.pt --data-dir data_rl --output-dir checkpoints_rl
python tests/smoke_test.py
```

`sekiro_common.py` and `rl_env.py` are imported modules, not command-line tools.
For Colab, install `requirements_colab.txt`, place your own dataset in the
runtime, and run `train.py`; choose a run-output folder appropriate for your
runtime or mounted storage. No dataset or notebook is included.

## Design and safety

Training splits by session to prevent adjacent frames from leaking across
train/validation sets. Inputs use frame stacking; each output has its own
positive-class weight and metrics. Horizontal flipping is disabled because it
would change directional actions. Labels preserve taps and holds; playback
smoothing avoids interrupting held inputs. `sakura_dance` is a derived,
separate output for the L1/R1 combo. Session outcomes are recorded as win/loss.
The reward detector supplies scoring signals for optional PPO fine-tuning with
a behavior-cloning regularizer; it does not replace a calibrated dataset.
DAgger is available to collect human corrections when the policy drifts from
the recorded distribution.

Playback starts paused by design, has `--dry-run`, filters disabled controls,
and uses F10 as an emergency stop with release-on-exit cleanup. **Known issue:**
the current F9 playback handler changes a displayed pause flag, but that flag is
not passed through to the running loop, so F9 does not actually pause/unpause
playback yet. Do not rely on F9 as a live safety control; see [TODO.md](TODO.md).

### Hotkeys

- **Recording (`record.py`):** F6 start, F7 mark win, F8 mark loss, F9 discard.
- **Playback (`play.py`):** F9 is intended to toggle pause (currently ineffective,
  see above); F10 stops and releases controls. Playback starts paused.
- **DAgger (`play_and_record.py`):** F11 toggles human takeover; physical input
  can also begin takeover. F10 stops and releases virtual controls.
- **RL (`rl_finetune.py` / `rl_env.py`):** F6 starts the next manually reset
  episode; F10 stops. The environment does not automate game resets.

## Legal and ethical use

For single-player, offline use only. You must own a legal copy of the game.
This project is not affiliated with FromSoftware or Activision. No game assets
or gameplay footage are included. Do not use this project against online
features or other players.

## Limitations and future work

Open work includes fixing first-attempt-only controller input recording and
playback F9 wiring, calibrating the currently zero-event perilous detector and
HUD reward regions, recording fixed-resolution and heal-focused sessions,
checking hardware lag, then training on Colab, evaluating, dry-running, testing
F10 with `joy.cpl`, and collecting DAgger data. Full details are in
[TODO.md](TODO.md). Current tests use synthetic or mocked data; they do not
establish real-game performance.
