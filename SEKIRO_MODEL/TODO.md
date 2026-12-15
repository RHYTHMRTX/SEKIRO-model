# Open work

- Fix and verify controller input being recorded only for the first attempt in
  a recorder run.
- Calibrate the perilous-attack detector; it currently finds zero events in the
  available recordings.
- Fix the playback F9 pause-state wiring before relying on live pause controls.
- Record at a fixed resolution on suitable hardware and check capture/loop lag
  statistics.
- Record heal-focused attempts to improve the sparse heal label.
- Calibrate reward-detector HUD regions against representative screenshots.
- Train on Colab, evaluate the resulting checkpoint, run playback in
  `--dry-run`, and test F10 release behavior with `joy.cpl` before trying live
  gameplay.
- After those checks, collect DAgger demonstrations and re-evaluate.
