#!/usr/bin/env bash
# Phase 0 on the Mac (no GPU): calibrate each player's rating offset + temperature for Allie and the student,
# then re-run the GothamChess engine test on 200 positions with 95% intervals, using that calibration.
#   bash student/run_calibrate.sh [student.pt]          GothamChess only (about 1.5-3 hours)
#   ALL=1 bash student/run_calibrate.sh [student.pt]    also calibrates your three players (adds about 1.5-2 hours)
# Everything lands in results/ (player data: never commit). Safe to stop: rerun skips nothing but loses nothing saved.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/.venv312/bin/python}"
ST="${1:-models/student_scale.pt}"
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
DESK="$HOME/Desktop/Chess Engine Expiremental"
[ -f "$ST" ] || { echo "student model not found at $ST (pass its path as the first argument)"; exit 1; }
mkdir -p results/strong
G=results/strong/GothamChess_chesscom.pgn
echo "== fetching GothamChess's Chess.com games (Nov-Dec 2026)"
"$PY" -m student.fetch_chesscom GothamChess 2026-11 2026-12 --out "$G"

ARGS=(--pgn "$G" --player GothamChess --split-date 2026-12-01)
if [ "${ALL:-0}" = "1" ]; then
  for P in AV959 AtomicDoc Legace1230; do
    F="$DESK/${P}_combined.pgn"
    [ -f "$F" ] && ARGS+=(--pgn "$F" --player "$P" --split-date "") || echo "  $F not found, skipped"
  done
fi
# --split-date "" = last 20% of that player's games by date are the test
echo "== step 1/2: calibration (rating offset + temperature), $(date +%H:%M)"
"$PY" -u -m student.calibrate_player --student "$ST" "${ARGS[@]}" --threads 8 \
  --out results/calibration.json 2>&1 | tee results/calibration.log

echo "== step 2/2: GothamChess engine test, 200 positions, calibrated, $(date +%H:%M)"
"$PY" -u -m student.engine_compare --student "$ST" --pgn "$G" --player GothamChess \
  --positions 200 --real-moves 0 --calib results/calibration.json --engine "$SF" --threads 8 \
  --out results/engine_compare_calibrated.json 2>&1 | tee results/engine_compare_calibrated.log

echo; echo "=== COPY EVERYTHING BELOW THIS LINE AND SEND IT TO CLAUDE ==="
sed -n '/== SUMMARY ==/,$p' results/calibration.log
grep -E "models loaded|rating offset|^== " results/engine_compare_calibrated.log
sed -n '/== OVERALL ==/,$p' results/engine_compare_calibrated.log
