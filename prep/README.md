# Prep trees: friction lines worked out ahead

Instead of one friction move at a time, a prep tree looks several of your moves ahead from a position (mainly
openings): at your turns the v2 friction move, at the player's turns their likely replies (s6v2 model + their own
opening book from the PGN) plus Stockfish's best reply. Lines A, B, C are your best few sound first moves.

- **Step 1 (in the app now):** every move the tree recommends is the move v2 would pick there, so it is never worse
  than v2 move by move. What it adds: the next move is ready the moment they reply, you see the whole lines and
  branches, and you can export them as PGN. If the game leaves the tree, the v2 engine answers as before.
- **Step 2 (experiment, not in the app):** `prep/tree_rank.py` picks the first move by line value instead.
  It is only worth using if `student/run_tree_replay.sh` shows it draws more real mistakes than v2 with a 95% range
  above zero (v4, a similar lookahead, did worse than v2).

Mac:

    bash student/run_prep_mac.sh AV959_combined.pgn AV959          # 10 most common positions after 4 half-moves
    MOVES="e4 c5" bash student/run_prep_mac.sh AV959_combined.pgn AV959
    bash student/run_tree_replay.sh                                 # step 2 test, 9 h per run, re-run to continue

In the app (`bash student/run_app_mac.sh`): "Build prep tree from here" (background, about 10-40 min), or
"Load saved trees" for the player's trees in `results/prep/<player>/` (git-ignored, never committed).

Tests: `python -m pytest prep/tests -q`
