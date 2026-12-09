# Big run: recipe v2 on ~15M positions, both GPUs

Goal: beat recipe v2 Run A (57.49% top-1 on the 2000+ October test, 2.8M positions) with much more and more varied data,
and find out whether the 26M model is worth being 2.5x slower than the 7.3M one on the Mac.

| Part | What |
| --- | --- |
| Lichess games | September 2026 (after Allie's data), all speeds except UltraBullet (bullet included), normal finishes and time losses, 10 rating bands by average rating (800-1000 ... 2400-2600, 2600+), equal quotas spread hour by hour over 1-27 Sept; ~12M positions |
| Held-back tests | Lichess 28-30 Sept, every band (`test_sep`); the recipe v2 test (Oct 2026, 2000+, `test_pilot`, the gate); over-the-board November 2026, 2400+ (`test_otb`) |
| Over-the-board | Lichess broadcast exports 2024-01 to 2026-10, both 2200+, average 2300+, all 2500+ games first, deduplicated; ~42k games, ~3M positions; the model sees `src = otb` |
| Labels | Allie 2.0, top 32 moves per position (the rest spread over the other legal moves), win/draw/loss; one labeller per GPU |
| Data | compact files read from disk in batches (~0.5 KB per position), rebuilt from the repo each session |
| Models | s6v2 (7.3M, 3 epochs) on GPU 0 and m23v2 (26M, 2 epochs) on GPU 1 at the same time, recipe v2 + source flag |
| Saving | every file uploaded when done; training every 20 min (mid-epoch resume); every process stops at the session deadline |
| GPU check | `gpu_log.csv` (nvidia-smi each minute), "GPU use" lines every 5 min, a warning if a busy-stage GPU sits under 50% for 10 min |

Gates (printed in `RESULTS_BIG.txt`): s6v2 must beat 57.49% on `test_pilot` by 1+ point (else more data alone is not
enough); m23v2 is kept only if it beats s6v2 by 2+ points.

## Run (Kaggle)
1. Import `student/kaggle_big_run.ipynb` (branch `claude/project-thread-xd9lsg`). Right panel: **GPU T4 x2**, **Internet On**,
   Add-ons > Secrets: `HF_TOKEN` ticked.
2. Save Version > **Save & Run All (Commit)**. Close the tab.
3. When it ends, open Output > `RESULTS_BIG.txt`. If it says **STOPPED**, Save & Run All again. Expect 3-4 sessions.

## Local check (no GPU)
    python -m pytest -q student/tests       # includes a full CPU run: selection, 2 labelling workers, build, 2 models side by side, rerun
