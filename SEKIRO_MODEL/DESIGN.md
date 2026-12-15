# Design notes

## Behavior cloning before reinforcement learning

Behavior cloning (BC) learns directly from recorded human frames and controller
labels. It is the initial policy because it needs no automated game reset or
reward shaping. The optional RL stage starts from a BC checkpoint and regularizes
updates toward that policy; a reward detector can provide feedback, but its
signals need calibration before gameplay use.

## Data boundaries and visual context

The train/validation split is by whole session, not by frame. Neighboring frames
are highly correlated, so splitting frames from one attempt across both sets
would leak nearly identical situations and inflate validation results. A frame
stack supplies short-term motion context that a single screenshot cannot show.

Horizontal flipping is not used: it would invert directional movement and could
change the meaning of attack/deflect situations. Each action output receives an
independent positive-class weight and is evaluated with per-output metrics,
because frequent idle/guard labels can otherwise hide failure on rare actions.

## Actions, holds, and distribution shift

Labels are multi-output and frame-aligned. A tap is represented by its short
pressed interval; a hold stays active across frames. Playback smoothing must
not fragment held inputs. `sakura_dance` is derived when L1 and R1 begin within
the configured combo window; during the combo, the component labels are masked
so the model can learn one distinct action.

BC can drift when the policy reaches states absent from the recordings
(distribution shift). DAgger addresses this by collecting human corrections
while the policy is running. It should follow offline evaluation and cautious
dry runs rather than replace them.

## Outcomes, rewards, and safety

Win/loss outcome metadata lets training select and weight complete attempts.
The reward detector estimates HUD changes and boss events for optional RL
scoring; it is not a substitute for checking detector calibration. RL resets
are manual so the environment does not take control of game progression.

Playback is intended to start paused, offers `--dry-run`, excludes disabled
controls, and uses F10 as a kill-switch with release cleanup. F9 currently
updates a pause flag that the playback loop does not consume; this known issue
is tracked in TODO.md. Live use should wait until the pause path and real
hardware behavior have been verified.
