#!/usr/bin/env bash
# Mac: the two friction-engine tests (s6v2 as the engine's opponent model) on TOP players' recent Chess.com games.
# Safe to stop and rerun: finished downloads, positions and games are kept.
# Reports: results/friction_tests_top/replay/report.html and .../match/report.html
#   cd ~/friction_student && bash student/run_friction_tests.sh          # both tests (about 4 hours)
#   ONLY=replay bash student/run_friction_tests.sh                       # just test 1 (about 1.5 hours)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/.venv312/bin/python"; [ -x "$PY" ] || PY="$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python"
"$PY" -m pip install -q torch transformers accelerate huggingface_hub python-chess numpy
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
[ -x "$SF" ] || { echo "Stockfish not found: brew install stockfish"; exit 1; }
echo "== Picking players: downloading recent games of the top candidates (games since 1 Nov 2026 only)"
"$PY" -m student.pick_players --since 2026-11-01 --months 2026-11 2026-12 --keep 5
PLAYERS=($(cat results/strong/players.txt))        # usernames have no spaces
OUT=results/friction_tests_top
run() { caffeinate -dims "$PY" -u -m student.friction_tests "$@" --engine "$SF" --threads 8 --out "$OUT"; }
if [ "${ONLY:-}" != "match" ]; then
  echo "== Test 1: replay of their real games"
  for P in "${PLAYERS[@]}"; do
    run replay --pgn "results/strong/${P}_chesscom.pgn" --player "$P" --since 2026-11-01 --positions 120
  done
fi
if [ "${ONLY:-}" != "replay" ]; then
  echo "== Test 2: stand-in matches vs an Allie bot playing like the player (the two most active players)"
  for P in "${PLAYERS[@]:0:2}"; do
    run match --pgn "results/strong/${P}_chesscom.pgn" --player "$P" --openings 8
  done
fi
"$PY" -m student.friction_tests report --out "$OUT"          # one combined report for all players
open $OUT/replay/report.html 2>/dev/null || true
open $OUT/match/report.html 2>/dev/null || true
echo; echo "=== Send Claude the two report.md files ($OUT/replay and match), or paste below ==="
for t in replay match; do f=$OUT/$t/report.md; [ -f "$f" ] && sed -n '1,40p' "$f"; done
