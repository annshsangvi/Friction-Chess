#!/usr/bin/env bash
# The Friction Chess web app with the v2 engine (s6v2 student as the opponent model), on the Mac.
#   bash student/run_app_mac.sh          then open http://127.0.0.1:5000
# First run installs Flask into the same Python as the engine and downloads the model (asks for the HF token once).
# Put a player's PGN (e.g. AV959_combined.pgn) in this folder to pick positions from their games.
# The app works out the next positions in the background while you think ("Ready" next to the button).
# FRICTION_THREADS=8 / FRICTION_HASH_MB=2048 change Stockfish's settings; time them with v2/speed_check.py.
set -euo pipefail
cd "$(dirname "$0")/.."
for c in "${PY:-}" "$HOME/.venv312/bin/python" "$HOME/Desktop/Chess Engine Expiremental/v2/.venv312/bin/python" python3; do
  [ -n "$c" ] && [ -x "$(command -v "$c" 2>/dev/null || echo "$c")" ] && "$c" -c "import torch, chess" 2>/dev/null && { PY="$c"; break; }
done
[ -n "${PY:-}" ] || { echo "no Python with torch + python-chess found; set PY=/path/to/python"; exit 1; }
"$PY" -c "import flask" 2>/dev/null || "$PY" -m pip -q install "flask>=3.0"
"$PY" -c "import huggingface_hub" 2>/dev/null || "$PY" -m pip -q install huggingface_hub
[ -f models/student_big_s6v2.pt ] || "$PY" -m student.fetch_model
command -v stockfish >/dev/null || [ -x /opt/homebrew/bin/stockfish ] || [ -n "${STOCKFISH_PATH:-}" ] \
  || { echo "Stockfish not found: brew install stockfish (or set STOCKFISH_PATH)"; exit 1; }
echo "Open http://127.0.0.1:5000 in your browser (Ctrl+C here to stop)."
exec "$PY" app.py
