# Phase 1: Allie 2.0 speed test

Gate A passes if either: **<= 2 ms/position batched on a Kaggle GPU in FP16**, or **<= 30 ms/position on the Mac (int8, CPU)**.
Earlier Colab T4 result for comparison: 111 ms/position (BF16, one at a time).

## Kaggle (free GPU)
1. Go to kaggle.com, sign up or log in. Open Settings > Phone verification and verify your phone (needed for Internet and GPU in notebooks).
2. New Notebook > File > Import Notebook > upload `bench/kaggle_allie_speed.ipynb` (or paste its GitHub URL).
3. Right panel: Session options > Accelerator **GPU T4 x2** (or P100), Internet **On**.
4. Run All. Download is about 11 GB; allow 20-40 min. Outputs are saved in `/kaggle/working/` (`kaggle_bf16.json`, `kaggle_bf16_torch.json`, `kaggle_fp16.json`, `kaggle_bf16_e8.json`) and printed in each cell.
5. Send me the JSON printed by each cell (or the three files). If a cell fails, send its last 30 lines.

## Mac (M1 Pro, CPU int8)
1. Quit big apps (Chrome, Docker). The model needs about 7-11 GB of the 16 GB.
2. In Terminal: `git clone -b claude/project-thread-dwx8hj https://github.com/annshsangvi/Friction-Chess.git ~/friction_phase1 && cd ~/friction_phase1/bench && bash mac_allie_speed.sh`
   (or run it from your existing repo folder after `git fetch && git checkout claude/project-thread-dwx8hj`).
3. First run downloads about 11 GB. When done, send me `mac_allie_int8.json` and `mac_allie_int8_e8.json`.

## What the script reports
`next_move_ms` (one game extended by a move, uses the cache), `independent_ms` (unrelated positions, what search does),
`batched_ms_per_pos` (only if Allie exposes a batch method; the script prints the methods it found), a Gate A verdict,
and, with `--compare-to bf16`, FP16-vs-BF16 top-1 agreement and total-variation distance (accuracy unchanged if >= 97% agreement and TV <= 0.03).
Positions come from two famous public-domain games, or from `--testset` for real elite games.

Caveat: written without access to Allie's source (not reachable from my sandbox), so the FP16 cast and the batch-method probe are best effort; the script reports what it could not do rather than failing.
