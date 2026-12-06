# Opponent-model benchmark (elite over-the-board games)

Question: which model best predicts what 2400+ players actually play, and is it fast enough for the
friction engine? Candidates: plain Maia-2 (MIT, our base), our `elite_base.pt` (Maia-2 head trained
on 20k elite games), Allie 2.1 / 2.0 (MIT) and Maia-3 5M/23M/79M (AGPL: **evaluation only**, installed
with pip into the benchmark environment, never copied into this repo or shipped).

Nothing here changes existing code. Data, weights and results stay out of git (`bench_data/`,
`bench_results/` are ignored). TWIC games are personal use only: never publish them.

## Files
| file | does |
|---|---|
| `build_testset.py` | elite test set: played on/after 2026-11-01, both 2400+, classical, deduped, minus anything in our elite training data (`--exclude elite_games.jsonl`) |
| `run_benchmark.py` | scores one model on the test set (20 positions per game after ply 10, same positions for every model); resumable |
| `label_positions.py` | optional Stockfish labels: non-trivial positions and imperfect moves (lost >= 50 cp) |
| `speed.py` | ms per position the way the engine calls the model (next move, search siblings one by one, batched) and peak memory |
| `report.py` | tables with 95% bootstrap intervals over games, paired differences vs plain Maia-2, by rating band |
| `predictors.py`, `common.py` | model adapters, shared position choice |
| `colab_benchmark.ipynb` | part 1 on a free T4 |
| `tests/test_bench.py` | 8 tests, no weights or network needed |

## Why games after 1 Nov 2026
Allie 2.1 finished training on 28 Oct 2026. Its Lichess data runs to Aug 2026, but its over-the-board
data (TWIC, PGN Mentor, Lichess broadcasts) was downloaded whole with no date cut-off
(`src/allie/data/external.py` takes TWIC from issue 920 to the latest), so only games played after
training ended are certainly unseen. Our own elite training set used TWIC up to issue 1673
(30 Nov 2026), so `--exclude` is needed and the builder reports how many games it removed.

## Part 1: Colab (free T4), about 1.5-2 hours
1. Upload `bench_tools.zip` to My Drive root, open `colab_benchmark.ipynb` in Colab, T4 runtime, Run all.
2. It writes `My Drive/friction_elite/bench/testset.jsonl`, `testset.meta.json` and `results/`.

## Part 2: Mac (Allie, and speed for everything)
Download `friction_elite/bench/testset.jsonl`, `testset.meta.json` into `bench/bench_data/` and the
`results/` folder's files into `bench/bench_results/`. Then:
```
cd ~/Desktop/"Chess Engine Expiremental"/bench
source ~/.venv312/bin/activate
pip install -U maia2 pyzstd psutil transformers accelerate huggingface_hub
pip install git+https://github.com/CSSLab/maia3        # AGPL, evaluation only
# Allie downloads 18 GB (2.1) / 11 GB (2.0) into ~/.cache/huggingface; close other apps first.
caffeinate -i python run_benchmark.py --model allie-2.1 --max-games 500
caffeinate -i python run_benchmark.py --model allie-2.1 --max-games 500 --allie-no-clock   # fair vs Maia (no clock)
python speed.py --model maia2 --device mps
python speed.py --model maia3-79m --device mps
python speed.py --model allie-2.1
python report.py --models maia2 elite maia3-5m maia3-23m maia3-79m --out bench_results/report_maia_all.md
python report.py --models maia2 elite maia3-79m allie-2.1 allie-2.1-noclock --out bench_results/report_with_allie.md
```
If Allie 2.1 runs out of memory (it needs about 9.8 GB on top of macOS), use `--model allie-2.0`
(6.4 GB). On a Mac, Allie runs on the CPU with its PyTorch reference code (its fast Rust kernels are
Linux x86-64 only), so expect it to be several times slower than its published 14 ms.

## How to read the report
* **top-1 %**: how often the model's most likely move is the move played. **log-loss**: average
  -ln(probability given to the played move); lower is better, and it is the number the friction
  engine depends on, because it uses the whole probability spread, not just the top move.
* `[a, b]` is a 95% interval. "vs maia2" columns are paired: if the interval excludes 0, the
  difference is real for this test set.
* Rows **Non-trivial** (no single forced move) and **Imperfect moves** (the player lost >= 50 cp)
  matter most: the engine wants to know which mistakes a player is likely to make.
* Suggested decision rule (from the plan Annsh approved: Maia-2 stays unless Allie wins clearly): keep Maia-2 unless Allie beats the best Maia-2 variant clearly, i.e.
  log-loss at least 0.05 lower and top-1 at least 2 points higher with intervals excluding 0, on all
  and imperfect positions, **and** its "search siblings" time is affordable for the engine.
