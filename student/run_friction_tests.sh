#!/usr/bin/env bash
# Mac: the two friction-engine tests (s6v2 as the engine's opponent model). Safe to stop and rerun: finished
# positions and games are kept. Reports: results/friction_tests/replay/report.html and .../match/report.html
#   cd ~/friction_student && bash student/run_friction_tests.sh            # both tests (about 4 hours)
#   ONLY=replay bash student/run_friction_tests.sh                         # just test 1 (about 1 hour)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/.venv312/bin/python"; [ -x "$PY" ] || PY="$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python"
"$PY" -m pip install -q torch transformers accelerate huggingface_hub python-chess numpy
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
[ -x "$SF" ] || { echo "Stockfish not found: brew install stockfish"; exit 1; }
D="$HOME/Desktop/Chess Engine Expiremental"
G=results/strong/GothamChess_chesscom.pgn
mkdir -p results/strong
[ -s "$G" ] || "$PY" -m student.fetch_chesscom GothamChess 2026-11 2026-12 --out "$G"
# Ratings: the models use the Lichess scale. Chess.com ratings of low-rated players are far lower than their Lichess
# equivalent; +400 is a ROUGH guess for them (never calibrated). GothamChess: no offset.
LOW_OFFSET="${LOW_OFFSET:-400}"
run() { caffeinate -dims "$PY" -u -m student.friction_tests "$@" --engine "$SF" --threads 8; }
if [ "${ONLY:-}" != "match" ]; then
  echo "== Test 1: replay of real games (since 1 Oct 2026; players with too few use all their games)"
  for P in AV959 AtomicDoc Legace1230; do
    F="$D/${P}_combined.pgn"
    if [ -f "$F" ]; then
      N=$("$PY" -c "import sys;sys.path.insert(0,'.');from student.friction_tests import load_games as l;print(len(l('$F','$P','2026-10-01')))")
      S="2026-10-01"; [ "$N" -ge 30 ] || S=""
      run replay --pgn "$F" --player "$P" --since "$S" --offset "$LOW_OFFSET" --positions 120
    fi
  done
  run replay --pgn "$G" --player GothamChess --since 2026-11-01 --positions 150
fi
if [ "${ONLY:-}" != "replay" ]; then
  echo "== Test 2: stand-in matches vs an Allie bot playing like the player"
  run match --pgn "$G" --player GothamChess --openings 10
  [ -f "$D/AV959_combined.pgn" ] && run match --pgn "$D/AV959_combined.pgn" --player AV959 --offset "$LOW_OFFSET" --openings 10
fi
"$PY" -m student.friction_tests report          # one combined report for all players
open results/friction_tests/replay/report.html 2>/dev/null || true
open results/friction_tests/match/report.html 2>/dev/null || true
echo; echo "=== Send Claude the two report.md files, or paste everything below ==="
for t in replay match; do f=results/friction_tests/$t/report.md; [ -f "$f" ] && sed -n '1,40p' "$f"; done
