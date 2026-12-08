# Recipe v2 test: Run A and Run B

Question: do the architecture and training changes from the Allie / Maia-3 study beat the current recipe on the same data?

| | Model | What changes vs the scale test |
| --- | --- | --- |
| Baseline | scale test, s6 (6.6M), v1 recipe | nothing (53.31% top-1, already done) |
| Run A | `s6v2` (7.3M) | board attention bias; clocks as Fourier features plus the previous think time, 10% of positions without clocks; ratings into every square; first board repeated in empty history; RMSNorm, QK-norm, SwiGLU, zero-init outputs, no dropout; think-time head (63 classes, real think times, weight 0.2); Muon for block matrices; warmup then linear decay to 0.1%; 50/50 blend of final and averaged weights if better on validation |
| Run B | `s6v2_nogab` (6.6M) | Run A without the board attention bias |

Same 43,000 Lichess 2026-10 games (2000+), same Allie 2.0 labels, same validation and test games (pilot8k split),
6 epochs, batch 512, learning rate 1e-3.

## Decision rules (printed in RESULTS_AB.txt)
- Run A beats 53.31% by at least 1 point top-1, or log-loss by at least 0.03 -> adopt recipe v2 for the big run.
  Otherwise keep v1 and spend GPU hours on data.
- Run A minus Run B >= 0.5 points -> keep the attention bias; <= 0.3 points (and < 0.01 log-loss) -> drop it.
- Allie's own top-1 on the test set must be 60.90% (as in the scale test), otherwise the test sets differ (a warning is printed).

## How to run (Kaggle)
1. One time: make a Hugging Face **write** token (huggingface.co > Settings > Access Tokens), and in the Kaggle
   notebook: Add-ons > Secrets > add `HF_TOKEN`, and tick it for this notebook.
2. Import `student/kaggle_recipe_v2.ipynb` (branch `claude/project-thread-9suhjg`). Right panel: GPU T4 x2, Internet On.
3. Optional (saves about 1.5 GPU hours of labelling): Add Input > Your Work > the scale-test notebook (its output).
4. Save Version > Save & Run All (Commit). Close the tab; it runs by itself.
5. Open the saved version's Output > `RESULTS_AB.txt`. If it says STOPPED, Save & Run All again: it continues.

Saving: a resume drill through Hugging Face must pass first; training saves every 20 minutes and at each epoch end
(model, optimizers, schedule, scaler, weight average, step, shuffle position, random state) to the private repo
`<you>/friction-ckpt` (folders `train_abA_s6v2`, `train_abB_s6v2_nogab`, `labels_scale43k`, `ab`), keeps the last 2,
and the job stops itself after 7 hours. The deadline is set once per session (retries share it), each attempt is
killed by `timeout` 15 minutes after it, the Python processes exit hard (no lingering upload thread can keep the session
alive), and the last cell prints NOTEBOOK FINISHED. Worst case about 7.5 h of Kaggle's 12 h session limit. Nothing player-specific is involved; no model goes to GitHub.

## Local check (no GPU)
    python -m pytest -q student/tests            # includes an end-to-end run of run_ab on fake labels
    python -m student.resume_drill --preset toyv2 --device cpu
