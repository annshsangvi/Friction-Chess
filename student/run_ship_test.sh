#!/usr/bin/env bash
# Mac: test the shipped s6v2 inside the friction engine, against Allie 2.0 as the reference, on your three players
# and GothamChess (same test as on 8 Dec, so the numbers compare with the old student). About 1.5-2.5 hours.
# Also saves the bigger m23v2 next to it (models/, kept for later; it is on Hugging Face too).
#   cd ~/friction_student && bash student/run_ship_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/.venv312/bin/python"; [ -x "$PY" ] || PY="$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python"
"$PY" -m pip install -q torch transformers accelerate huggingface_hub python-chess numpy pytest
if [ -z "${HF_TOKEN:-}" ]; then echo "Paste your Hugging Face token, then Enter (not shown):"; read -rs HF_TOKEN; echo; fi
export HF_TOKEN
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
[ -f models/student_big_m23v2.pt ] || "$PY" -m student.fetch_model --remote train_big_m23v2/student_big_m23v2.pt \
    --out models/student_big_m23v2.pt
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
[ -x "$SF" ] || { echo "Stockfish not found: brew install stockfish"; exit 1; }
"$PY" -m pytest -q student/tests/test_policy.py student/tests/test_student.py -k "policy or engine_compare"
D="$HOME/Desktop/Chess Engine Expiremental"
mkdir -p results/strong
G=results/strong/GothamChess_chesscom.pgn
[ -s "$G" ] || "$PY" -m student.fetch_chesscom GothamChess 2026-11 2026-12 --out "$G"
ARGS=()
for P in AV959 AtomicDoc Legace1230; do
  F="$D/${P}_combined.pgn"; [ -f "$F" ] && ARGS+=(--pgn "$F" --player "$P") || echo "  $F not found, skipped"
done
ARGS+=(--pgn "$G" --player GothamChess)
caffeinate -dims "$PY" -u -m student.engine_compare --student models/student_big_s6v2.pt "${ARGS[@]}" \
  --positions 30 --real-moves 300 --engine "$SF" --threads 8 \
  --out results/engine_compare_s6v2.json 2>&1 | tee results/engine_compare_s6v2.log
echo; echo "=== COPY EVERYTHING BELOW THIS LINE AND SEND IT TO CLAUDE ==="
grep -E "models loaded|^== |engine:|own moves:" results/engine_compare_s6v2.log
sed -n '/== OVERALL ==/,$p' results/engine_compare_s6v2.log
