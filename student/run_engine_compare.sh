#!/usr/bin/env bash
# Mac: friction engine with Allie vs the student on your player PGNs. Run from the repo folder:
#   bash student/run_engine_compare.sh            (optional: path to student_scale.pt as the first argument)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/.venv312/bin/python"; [ -x "$PY" ] || PY="$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python"
"$PY" -m pip install -q torch transformers accelerate huggingface_hub python-chess numpy pytest
ST="${1:-}"
if [ -z "$ST" ]; then
  ST=$(find "$HOME/Downloads" "$HOME/Desktop" "$HOME/Documents" "$HOME/friction_student" -maxdepth 4 -name 'student_scale*.pt' 2>/dev/null | head -1 || true)
fi
if [ -z "$ST" ]; then
  Z=$(find "$HOME/Downloads" -maxdepth 2 -name '*.zip' -newer "$HOME/friction_student/student/SCALE.md" 2>/dev/null | head -5 || true)
  echo "student_scale.pt not found in Downloads/Desktop/Documents. If it's inside a zip, unzip it and rerun:"
  echo "  bash student/run_engine_compare.sh /path/to/student_scale.pt"; echo "Recent zips: $Z"; exit 1
fi
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
[ -x "$SF" ] || { echo "Stockfish not found: brew install stockfish"; exit 1; }
D="$HOME/Desktop/Chess Engine Expiremental"
echo "student: $ST ($(ls -lh "$ST" | awk '{print $5, $6, $7, $8}'))"; echo "stockfish: $SF"
"$PY" -m pytest -q student/tests -k engine_compare
mkdir -p results
"$PY" -u -m student.engine_compare --student "$ST" \
  --pgn "$D/AV959_combined.pgn" --player AV959 \
  --pgn "$D/AtomicDoc_combined.pgn" --player AtomicDoc \
  --pgn "$D/Legace1230_combined.pgn" --player Legace1230 \
  --positions 30 --real-moves 300 --engine "$SF" --threads 8 \
  --out results/engine_compare.json 2>&1 | tee results/engine_compare.log
echo; echo "=== COPY EVERYTHING BELOW THIS LINE AND SEND IT TO CLAUDE ==="
grep -E "models loaded|^== |engine:|own moves:" results/engine_compare.log
sed -n '/== OVERALL ==/,$p' results/engine_compare.log
