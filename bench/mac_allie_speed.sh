#!/usr/bin/env bash
# Phase 1, Mac half: Allie 2.0 int8 on the CPU (M1 Pro). Run from the repo's bench/ folder:
#   bash mac_allie_speed.sh            (uses ~/.venv312 if it exists; else makes bench/.venv_allie)
# First run downloads the model (~11 GB) from Hugging Face; close other big apps (needs ~7-11 GB RAM).
set -euo pipefail
cd "$(dirname "$0")"
if [ -x "$HOME/.venv312/bin/python" ]; then PY="$HOME/.venv312/bin/python"
else python3 -m venv .venv_allie && PY="$PWD/.venv_allie/bin/python"; fi
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q torch transformers accelerate huggingface_hub python-chess
echo "== Allie 2.0, int8, 8 threads =="
"$PY" allie_speed.py --device cpu --threads 8 --out mac_allie_int8.json
echo "== Allie 2.0, int8, 8 threads, half the experts =="
"$PY" allie_speed.py --device cpu --threads 8 --active-experts 8 --out mac_allie_int8_e8.json
echo "Done. Send me mac_allie_int8.json and mac_allie_int8_e8.json (they are in $(pwd))."
