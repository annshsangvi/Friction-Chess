#!/usr/bin/env bash
# Big run, step 1 (game selection) on a Mac instead of Kaggle CPU. Same code and same results as
# kaggle_big_select.ipynb: everything is saved to your private Hugging Face repo <you>/friction-ckpt (big/games/),
# where kaggle_big_run.ipynb looks for it. Safe to stop (Ctrl+C, sleep, Wi-Fi drop) and run again: finished game
# files and downloaded 512 MB parts are kept on Hugging Face and skipped.
# Usage (from the repo folder):  bash student/run_select_mac.sh
set -uo pipefail
cd "$(dirname "$0")/.."

if [ -z "${HF_TOKEN:-}" ]; then
  echo "Paste your Hugging Face WRITE token (huggingface.co/settings/tokens), then press Enter (it is not shown):"
  read -rs HF_TOKEN; echo
fi
export HF_TOKEN HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1

PY=$(command -v python3.12 || command -v python3)
if [ ! -x .venv_select/bin/python ]; then
  echo "one-time setup: Python packages in .venv_select (about 1 minute)"
  "$PY" -m venv .venv_select || exit 1
fi
.venv_select/bin/python -m pip -q install --upgrade pip >/dev/null
.venv_select/bin/python -m pip -q install numpy python-chess zstandard requests huggingface_hub || exit 1

HF_REPO=$(.venv_select/bin/python -c "import os; from huggingface_hub import HfApi; print(HfApi(token=os.environ['HF_TOKEN']).whoami()['name'] + '/friction-ckpt')") || { echo "token not accepted"; exit 1; }
echo "saving to the private repo $HF_REPO"

WORK="$HOME/friction_select_tmp"
mkdir -p "$WORK"
echo "free disk: $(df -h "$HOME" | tail -1 | awk '{print $4}') (this needs about 3 GB at a time)"
# caffeinate: keep the Mac awake while this runs (plug in the charger; the lid may stay open)
caffeinate -dims .venv_select/bin/python -m student.select_games --dir "$WORK/sel" --tmp "$WORK/parts" \
    --hf-repo "$HF_REPO" --workers 6 2>&1 | tee -a "$WORK/select.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -eq 0 ]; then
  rm -rf "$WORK"
  echo; echo "SELECTION FINISHED. Now run kaggle_big_run.ipynb on Kaggle (GPU T4 x2)."
else
  echo; echo "Stopped (code $rc). Run the same command again to continue; nothing finished is lost."
  echo "Log: $WORK/select.log"
fi
