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

## Run (Kaggle): two notebooks
Session 1 of the first launch (9 Dec) spent all 7 GPU hours in labelling with both GPUs mostly idle: game selection read the
30 GB month through one download stream and the GPUs waited for it. Selection now runs on its own, on the CPU:

1. **Step 1, CPU only (no GPU hours):** import `student/kaggle_big_select.ipynb`. Save dialog > Advanced Settings:
   **Accelerator None**, **Internet On**; Secrets: `HF_TOKEN`. Save & Run All (Commit). It downloads the month in 8 parallel
   byte ranges, scans it on all cores (same games as before, so files from the first run are kept) and ends with
   **SELECTION FINISHED**. If not, run it again.
2. **Step 2, GPU T4 x2:** import `student/kaggle_big_run.ipynb`, Accelerator **GPU T4 x2**, Internet On, `HF_TOKEN`.
   It stops in its first minute if step 1 has not finished. Both GPUs then only label (about 2-3 h for what is left),
   build, and train side by side.
3. When it ends, open Output > `RESULTS_BIG.txt`. If it says **STOPPED**, Save & Run All again.

## Run on Modal (one L4, when the Kaggle queue is stuck)
`student/modal_big_run.py` runs the same `run_big.py` on one Modal L4 (24 GB, native bf16, ~3x a T4 at fp32 training),
with the same HF saves, so Modal and Kaggle sessions can continue each other's work. Both models train one after the
other on the one GPU. Cost ~$1.12/h (GPU + 4 cores + 24 GiB), so the $30 monthly Starter credit is ~26 h.

Once, on the Mac:
    python3 -m pip install --user modal && python3 -m modal setup     # browser login
    python3 -m modal secret create huggingface HF_TOKEN=hf_...        # Hugging Face WRITE token
Modal needs a card on file for the $30 credit: in Settings > Usage & Billing set the **spend limit to $0** so nothing
beyond the credit can be charged (Modal stops work that would cost money).

Run (keeps going with the laptop closed):
    cd ~/friction_student && git fetch origin claude/project-thread-m8z6ds && git checkout -B modalrun FETCH_HEAD
    python3 -m modal run --detach student/modal_big_run.py            # both models, stops itself after 20 h
    python3 -m modal run student/modal_big_run.py --results           # later: print RESULTS_BIG.txt from HF
Progress: modal.com > Apps > friction-big-run > Logs. Logs are also copied to HF `big/logs/` at the end.
If the result says STOPPED, run the same command again. Modal may preempt a GPU job: it restarts it and it resumes from HF.

## Local check (no GPU)
    python -m pytest -q student/tests       # includes a full CPU run: selection, 2 labelling workers, build, 2 models side by side, rerun

## Result and the shipped model (14 Dec 2026)
s6v2 shipped: 58.64% top-1 on the recipe v2 test (Allie 60.90%), 54.08% over-the-board (Allie 55.95%), 0.19 ms/position.
m23v2 was +0.68 only (59.32%) at 2.5x the cost: not used. The model is `train_big_s6v2/student_big_s6v2.pt` in the HF repo.

Use it (Mac): `bash student/run_engine_mac.sh --opp-elo 1800 --my-elo 1700 --tc 180+2 --moves "e4 e5 Nf3 Nc6" --opp-clock 170 --my-clock 175`
(first run downloads the model to `models/`). In code: `student.policy.StudentPolicy` is a drop-in opponent model for
`v2/friction_v2.FrictionEngine` (and `--model student` is now the CLI default).
