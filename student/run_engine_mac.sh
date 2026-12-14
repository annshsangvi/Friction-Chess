#!/usr/bin/env bash
# The friction engine with the shipped student (s6v2) as the opponent model, on the Mac.
# First run downloads the model from your private Hugging Face repo into models/ (asks for the token once).
#   bash student/run_engine_mac.sh --opp-elo 1800 --my-elo 1700 --tc 180+2 --moves "e4 e5 Nf3 Nc6" \
#        --opp-clock 170 --my-clock 175
# Any friction_v2.py option works (--pgn FILE --player NAME adds that player's own opening habits, --plies 2, --json).
set -euo pipefail
cd "$(dirname "$0")/.."
for c in "${PY:-}" "$HOME/.venv312/bin/python" "$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python" python3; do
  [ -n "$c" ] && [ -x "$(command -v "$c" 2>/dev/null || echo "$c")" ] && "$c" -c "import torch, chess" 2>/dev/null && { PY="$c"; break; }
done
[ -n "${PY:-}" ] || { echo "no Python with torch + python-chess found; set PY=/path/to/python"; exit 1; }
"$PY" -c "import huggingface_hub" 2>/dev/null || "$PY" -m pip -q install huggingface_hub
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
exec "$PY" v2/friction_v2.py --model student "$@"
