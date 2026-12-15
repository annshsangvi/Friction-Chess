#!/usr/bin/env bash
# Build prep trees of friction lines against one player, on the Mac (overnight is fine; re-run to continue).
#   bash student/run_prep_mac.sh AV959_combined.pgn AV959                 # their 10 most common positions after 4 half-moves
#   COMMON=20 AT_PLY=6 HOURS=9 bash student/run_prep_mac.sh AV959_combined.pgn AV959
#   MOVES="e4 c5" bash student/run_prep_mac.sh AV959_combined.pgn AV959   # one position you choose
# Trees go to results/prep/<player>/ (.json for the app's "Load saved trees", .pgn with every line, .md in words).
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { echo "usage: bash student/run_prep_mac.sh PLAYER_combined.pgn PLAYER"; exit 1; }
for c in "${PY:-}" "$HOME/.venv312/bin/python" "$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python" python3; do
  [ -n "$c" ] && [ -x "$(command -v "$c" 2>/dev/null || echo "$c")" ] && "$c" -c "import torch, chess" 2>/dev/null && { PY="$c"; break; }
done
[ -n "${PY:-}" ] || { echo "no Python with torch + python-chess found; set PY=/path/to/python"; exit 1; }
"$PY" -c "import huggingface_hub" 2>/dev/null || "$PY" -m pip -q install huggingface_hub
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
command -v stockfish >/dev/null || [ -x /opt/homebrew/bin/stockfish ] || [ -n "${STOCKFISH_PATH:-}" ] \
  || { echo "Stockfish not found: brew install stockfish (or set STOCKFISH_PATH)"; exit 1; }
WHERE=(--common "${COMMON:-10}" --at-ply "${AT_PLY:-4}")
[ -n "${MOVES:-}" ] && WHERE=(--moves "$MOVES")
caffeinate -dims "$PY" -u -m prep.build_tree --pgn "$1" --player "$2" "${WHERE[@]}" --max-hours "${HOURS:-9}" \
  ${EXTRA:-}
echo; echo "Trees are in results/prep/$2/. In the app: load $2's games, then 'Load saved trees'."
