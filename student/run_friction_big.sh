#!/usr/bin/env bash
# Mac: the big, conclusive version of the friction tests. v2 and v4 run on exactly the same positions/openings.
# Each run stops by itself after HOURS (default 9) and saves everything; run the same command again to continue.
#   cd ~/friction_student && bash student/run_friction_big.sh              # replay test, one night per run
#   ONLY=match bash student/run_friction_big.sh                            # stand-in matches (after the replay test)
# Reports: results/friction_big/replay_compare/report.html (v2 vs v4), replay_v2/, replay_v4/, match_v2/, match_v4/
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/.venv312/bin/python"; [ -x "$PY" ] || PY="$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python"
"$PY" -m pip install -q torch transformers accelerate huggingface_hub python-chess numpy
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
[ -x "$SF" ] || { echo "Stockfish not found: brew install stockfish"; exit 1; }
[ -s results/strong/players.txt ] || "$PY" -m student.pick_players --since 2026-11-01 --months 2026-11 2026-12 --keep 5
PLAYERS=($(cat results/strong/players.txt))
OUT=results/friction_big
COMMON=(--engine "$SF" --threads 8 --out "$OUT" --engine-version v2,v4 --max-hours "${HOURS:-9}"
        --root-depth 14 --reply-depth 10 --inner-depth 10 --judge-depth 12)
ARGS=()
if [ "${ONLY:-replay}" = "replay" ]; then
  for P in "${PLAYERS[@]}"; do ARGS+=(--pgn "results/strong/${P}_chesscom.pgn" --player "$P"); done
  echo "== Replay test on ${PLAYERS[*]} (up to 2000 positions each, players take turns)"
  caffeinate -dims "$PY" -u -m student.friction_tests replay "${ARGS[@]}" "${COMMON[@]}" \
      --since 2026-11-01 --positions 2000 --filter-depth 10
  R="$OUT/replay_compare/report"
else
  for P in "${PLAYERS[@]:0:2}"; do ARGS+=(--pgn "results/strong/${P}_chesscom.pgn" --player "$P"); done
  echo "== Stand-in matches for ${PLAYERS[*]:0:2} (40 openings each; Stockfish, v2 and v4 play every opening)"
  caffeinate -dims "$PY" -u -m student.friction_tests match "${ARGS[@]}" "${COMMON[@]}" --openings 40 --max-plies 70
  R="$OUT/match_v4/report"
fi
open "$R.html" 2>/dev/null || true
echo; echo "=== Paste this to Claude (or send $OUT/replay_v2/report.md, replay_v4/report.md and $R.md) ==="
sed -n '1,30p' "$R.md"
