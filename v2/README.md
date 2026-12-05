# Friction Chess v2 — opponent-model engine

v1 shifted Stockfish scores by 1–5cp using game-level win rates, so it nearly always
played Stockfish's move. v2 asks a move-prediction model **what this opponent is likely
to reply**, checks those replies with Stockfish, and picks the sound move where they
are most likely to go wrong.

## How a move is chosen
1. Deep Stockfish search (`--root-depth 18`, `--root-multipv 8`). A move is *sound* if it
   loses ≤ `--cap-cp 50` **and** ≤ `--cap-wp 0.03` win probability vs the best move.
2. For each sound move, the opponent model gives reply probabilities. We take the likeliest
   replies (until 90% of the probability or 6 moves) and evaluate each at `--reply-depth 12`.
3. `gain` = how much win probability they're expected to give away; replies we didn't
   look at are assumed to be their best move. `blunder` = chance of a reply costing ≥15%.
4. Score = deep win prob + `--friction-weight` × gain. Weight 1 = expectimax vs the model,
   0 = plain Stockfish. `--plies 2` also looks one more move pair deep (≈10–20× slower).

## Opponent model
- **Maia-2** (`pip install maia2`, MIT licence, Python 3.10–3.12, runs on Apple `mps`).
  Weights download from Google Drive on first use. `blitz` model by default (most games are bullet/blitz).
- **Personal book** on top: in positions the player has actually reached before, their own
  choices are blended in (`--book-k 4`).
- **Fine-tune** (`finetune_maia2.py`): trains Maia-2 on the player's older games, validates
  on their newest 20%, and only saves if it beats the base model.
- Maia-2's lowest rating bucket is "<1100 Lichess". AV959 (≈400 chess.com), Legace1230 and
  AtomicDoc all fall in or near it, so the fine-tune is what makes it *their* model.

## Setup (Mac)
```bash
cd "Chess Engine Expiremental/v2"
python3.12 -m venv .venv && source .venv/bin/activate   # maia2 needs Python <= 3.12
pip install maia2 chess pytest
python -m pytest tests -q
```

## Run
```bash
# one position
python friction_v2.py --player AV959 --pgn ../AV959_combined.pgn --device mps --fen "<FEN>"
# personal model (≈ minutes on mps)
python finetune_maia2.py --player AV959 --pgn ../AV959_combined.pgn --mode head --device mps
python friction_v2.py --player AV959 --pgn ../AV959_combined.pgn --checkpoint AV959_maia2_head.pt --fen "<FEN>"
# benchmarks (held-out recent games only)
python benchmark_v2.py calibration --player AV959 --pgn ../AV959_combined.pgn -n 300 --device mps
python benchmark_v2.py soundness   --player AV959 --pgn ../AV959_combined.pgn -n 200 --device mps
```
Add `--checkpoint …` to compare fine-tuned vs base. Results go to `results/*.json`.
Soundness headline is **win-% loss** (`avg_loss_win_pct` etc.). Centipawn stats (`*_cp_non_mate`) skip positions
where either score is a forced mate, because mate counts as ~10,000cp; those are counted under `mate_*`.

## Files
| file | what |
|---|---|
| `friction_v2.py` | the engine (`FrictionEngine.choose(board)`) + CLI |
| `opponent_model.py` | Maia-2 wrapper, personal book, Stockfish-softmax fallback |
| `sf_eval.py` | cached Stockfish wrapper, win-prob curve |
| `pgn_data.py` | loads a player's PGN, chronological train/test split |
| `finetune_maia2.py` | per-player fine-tune |
| `benchmark_v2.py` | `soundness` (deep recheck of engine moves) and `calibration` (does the model predict their real mistakes) |
| `tests/` | logic tests with a scripted engine and model |

## Guesses to revisit (marked GUESS in the code)
- Caps 50cp / 3% win prob, blunder threshold 15%, book prior 4, reply depth 12.
- Fine-tune mode and learning rates; which of embedding/head/full works best is an experiment.
- Time controls are ignored: a bullet player's errors depend on the clock, which Maia-2 doesn't see.
- Not wired into `app.py` yet.
