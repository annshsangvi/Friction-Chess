# Friction Chess v3

v3 sits NEXT to v2 and imports it unchanged (`_v2path.py` finds `../v2`, or set `FRICTION_V2`).

## Piece 1: faster soundness benchmark
`benchmark_v3.py` asks the same question as `v2/benchmark_v2.py soundness`. Differences:
- Deep check finds Stockfish's best move first; if the engine played it, loss is 0 and the second deep search is skipped (exact).
- Each deep search has a time cap (`--check-secs`, default 25). `shallow_checks` in the summary counts searches that stopped before `--check-depth`.
- Defaults: `-n 40`, `--check-depth 22`. Progress line every 5 positions with time left.
- `--trust-root` (off by default): skip both deep checks when the engine's move equals the best move of its own root search. Much faster, slightly optimistic.
- Headline is win-% loss; cp stats skip forced-mate positions (counted separately as `mate_*`), same as v2.
Calibration mode is unchanged (use v2).

## Piece 2: opening tree
`opening_tree.py` builds the player's repertoire from the TRAINING split only, per colour, keyed by position without move counters (transpositions merge). In book = position seen in >= `--min-visits` games (default 3).
- `tree.info(board)` -> in_book, visits, familiarity (visits / (visits + min_visits)), usual moves
- `tree.earliest_exit(board, moves)` -> first of your sound moves (in the order given) that takes them out of book
- CLI prints: how long they stay in book, most common lines, where they usually leave theory ("player deviates" = they left, "opponent deviates" = their opponent's move left it)

`friction_v3.py`: v2 move selection plus `--opening-weight W` (default 0 = plain v2). Each SOUND candidate gets `score += W * (1 - familiarity after the move)`. The 50cp / 3% filter is v2's and untouched. Output shows a `book` column (in / OUT) and the earliest sound exit.

## Update: skip lost positions + eval cache
- Benchmark skips sampled positions where the engine's side is already lost (forced mate against, or best eval <= -600cp; change with `--skip-below-cp`) and keeps sampling until `-n` useful ones are collected. Summary reports `skipped_already_lost`.
- `eval_cache.py`: sqlite cache of Stockfish results keyed by position (FEN without move counters), depth and multipv, used by the benchmark and `friction_v3.py`. Folder: `v3/cache/` (gitignored, never commit; `--cache-dir` to move it, `--no-cache` to disable, delete the folder to reset). Deep checks cut off by `--check-secs` before reaching depth are not stored. Stockfish threads/hash are not part of the key. Rerun on the same positions and settings: near-instant for Stockfish, only Maia runs.

## Setting sweep: `sweep_v3.py`
Runs the benchmark's position set once and evaluates the engine at several settings (friction weight x plies x optional cap), sharing the Stockfish eval cache. Prints one table (avg/worst win% loss, share over 3%, deviation rate, predicted gain chosen vs SF move, blunder prob, s/move) and a recommended setting (largest predicted gain with worst loss within its cap). "Gain" is model-predicted, not measured against real opponents.
Each finished setting is saved in `results/<player>_sweep_v3.json`; re-run the same command to resume (a changed option starts a fresh file; `--fresh` forces it). Start with `caffeinate -i`.
`--quick`: 20 positions, weights 0/1/2, plies 1. Full: 40 positions, weights 0,0.5,1,2,4 x plies 1,2. Add `--caps 30,50,80` for the safety-cap sweep.
Targeted sweeps: `--weights 1 --plies-list 1,2 --multipv 8,12 --caps 50` (multipv = root candidate count). Plies 2 re-searches each reply position for our best inner moves, so expect it to cost several times more per move than plies 1; multipv 12 adds candidates (more reply searches) on top. Setting labels (and the resume key) include weight, plies, cap and multipv.
Sweep comparability: the position set is chosen once (reference root search of the first setting) and reused for every setting; "edge" = predicted gain of our move minus predicted gain of Stockfish's move on the same positions, and the recommendation ranks by edge. s/move and min depend on cache warmth.

---
# Added: difficulty, weakness report, clock, elite mode
All new options default to OFF; with defaults the engine behaves exactly as before. Every "gain" or "difficulty" number is
MODEL-PREDICTED or a heuristic, not measured against real opponents. Only the "loss" columns are measured (deep Stockfish).
Commands assume `cd ~/Desktop/"Chess Engine Expiremental"/v3`, the venv active (`source ~/.venv312/bin/activate`), and prefix long runs with `caffeinate -i`.

## Difficulty (`difficulty.py`, `--difficulty-weight`)
For the position after each sound candidate (opponent to move): how few replies are near-best (within 5 win%), the gap between best and
second-best reply, the length of the only-move streak along the principal line (up to 3 decisions, forced moves don't count), and the
model's probability mass on replies that lose >= 5 win%. `combined = 0.5 * structural + 0.5 * model error mass`, in 0..1 (mix and thresholds are heuristics, not fitted).
`--difficulty-weight W` adds `W * combined` to a sound candidate's score (try 0.02 to 0.05). The cap filter is never touched. Extra cost: one multipv-6 search plus up to 3 small searches per candidate (cached).
Sweep axis: `--difficulty-weights 0,0.02,0.05` (labels get `dw=`), or `--with-difficulty` to only MEASURE difficulty of our move vs Stockfish's. The table adds `diff ch`, `diff SF`, `d.edge`. Judge it by `edge` and `d.edge` together: a weight that raises difficulty but not the predicted edge, or costs loss, is not helping.
```
caffeinate -i python sweep_v3.py --pgn ../AV959_combined.pgn --player AV959 --checkpoint ../v2/AV959_maia2_head.pt \
  --device mps --threads 6 --engine /opt/homebrew/bin/stockfish -n 20 --weights 1 --plies-list 1 --difficulty-weights 0,0.03,0.06
```

## Weakness report (`weakness_report.py`)
Training-split games only. Per move: win% lost = wp(eval before) - wp(eval after) from one Stockfish search per position (default depth 12, through the eval cache). Positions already decided (|eval| > 500cp) are ignored. Grouped by opening line (first 12 moves), colour, phase, material, queens, tactical/quiet, eval state and time left; ranked by TOTAL win% lost. Bounded: `--max-games 200` (seeded sample), `--max-plies 80`, `--time-budget 45` minutes. Resumable: rerun the same command, finished evals come from the cache.
```
caffeinate -i python weakness_report.py --pgn ../AV959_combined.pgn --player AV959 --threads 6 --engine /opt/homebrew/bin/stockfish
```
Writes `results/AV959_weakness.json` (also holds the clock calibration). Estimate quality: single-search evals are noisy, so treat small groups (< ~30 moves) as hints.

## Clock (`clock.py`, `--opp-clock`)
Real: `%clk` times from the PGN (chess.com games have them; many Lichess ones don't, so check "moves have clocks" in the report), error rate by time left (<10s, 10-30s, >=30s), a shrunk error multiplier per bucket (buckets with < 30 moves stay at 1.0). `--opp-clock 20 --clock-calibration results/AV959_weakness.json` multiplies the opponent model's probability on NOT-near-best replies by the bucket multiplier and renormalises.
Approximated / not possible: Maia-2 has no clock input, so only the total error mass moves, not which error is played; one multiplier per bucket, same for all positions; the clock is held constant through the lookahead; "error" means >= 5 win% worse than best at a shallow search (depth 8, 12 moves); think time on the current move isn't subtracted. Works in `friction_v3.py`, `benchmark_v3.py`, `sweep_v3.py`.
```
python friction_v3.py --player AV959 --pgn ../AV959_combined.pgn --checkpoint ../v2/AV959_maia2_head.pt --device mps --engine /opt/homebrew/bin/stockfish \
  --opp-clock 8 --clock-calibration results/AV959_weakness.json
```

## Elite mode (`--elite`)
Preset for strong opponents: cap 30cp / 1.8% win, root depth 22, reply depth 16, 12 candidates, up to 8 replies. `--elite-plies 2` adds a second opponent ply (slow). Any value you pass explicitly (e.g. `--cap-cp 20`) beats the preset. `--elite-base PATH` loads an elite-trained Maia-2 checkpoint if the file exists (falls back with a warning if not; ignored when `--checkpoint` is given, because a per-player fine-tune replaces the base weights). With no PGN and no `--opp-elo`, the opponent rating defaults to 2400. Works in `friction_v3.py`, `benchmark_v3.py` (check the cap holds) and `sweep_v3.py` (default cap becomes 30).
```
python friction_v3.py --elite --fen "<FEN>" --opp-elo 2600 --device mps --engine /opt/homebrew/bin/stockfish
```
Tests: `python -m pytest tests -q` (no Stockfish or Maia needed).
