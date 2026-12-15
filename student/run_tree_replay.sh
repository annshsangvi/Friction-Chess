#!/usr/bin/env bash
# Mac: does choosing moves by prep-tree LINE value draw more real mistakes than v2's one-move pick?
# Same replay method as run_friction_big.sh (players' real games, same positions for both engines), restricted to
# the opening and early middlegame (half-moves 6-30), where prep trees are meant to be used.
# Each run stops by itself after HOURS (default 9) and saves everything; run the same command again to continue.
#   cd ~/friction_student && bash student/run_tree_replay.sh
# Report: results/tree_replay/replay_compare/report.html (v2 vs tree), plus replay_v2/ and replay_tree/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/.venv312/bin/python"; [ -x "$PY" ] || PY="$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python"
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
[ -x "$SF" ] || { echo "Stockfish not found: brew install stockfish"; exit 1; }
[ -s results/strong/players.txt ] || "$PY" -m student.pick_players --since 2026-11-01 --months 2026-11 2026-12 --keep 5
PLAYERS=($(cat results/strong/players.txt))
OUT=results/tree_replay
ARGS=()
for P in "${PLAYERS[@]}"; do ARGS+=(--pgn "results/strong/${P}_chesscom.pgn" --player "$P"); done
echo "== Replay test v2 vs tree on ${PLAYERS[*]} (opening and early middlegame, players take turns)"
caffeinate -dims "$PY" -u -m student.friction_tests replay "${ARGS[@]}" \
    --engine "$SF" --threads 8 --out "$OUT" --engine-version v2,tree --max-hours "${HOURS:-9}" \
    --root-depth 14 --reply-depth 10 --inner-depth 10 --judge-depth 12 \
    --tree-moves "${TREE_MOVES:-3}" --tree-lines 3 --tree-replies 3 \
    --since 2026-11-01 --positions 3000 --min-ply 6 --max-ply 30 --filter-depth 10
R="$OUT/replay_compare/report"
open "$R.html" 2>/dev/null || true
echo; echo "=== Paste this to Claude (or send $R.md) ==="
sed -n '1,30p' "$R.md"
