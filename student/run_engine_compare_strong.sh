#!/usr/bin/env bash
# Engine A/B test on STRONG players' recent Lichess games (in the student's 2000+ range, after Allie's training data).
#   bash student/run_engine_compare_strong.sh [student.pt] [user1 user2 ...]
# Games from 2026-11-01 on only (Allie never saw them). Downloads to results/strong/ (player data: never commit).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/.venv312/bin/python"
ST="${1:-models/student_scale.pt}"; shift || true
USERS=("$@"); [ ${#USERS[@]} -gt 0 ] || USERS=(GothamChess)
SINCE=$(( $(date -j -f "%Y-%m-%d %H:%M:%S" "2026-11-01 00:00:00" +%s 2>/dev/null || date -d 2026-11-01 +%s) * 1000 ))
SF=$(command -v stockfish || echo /opt/homebrew/bin/stockfish)
mkdir -p results/strong
ARGS=()
for U in "${USERS[@]}"; do
  F="results/strong/${U}.pgn"
  curl -sS -H "Accept: application/x-chess-pgn" \
    "https://lichess.org/api/games/user/${U}?since=${SINCE}&rated=true&perfType=bullet,blitz,rapid,classical&clocks=true&max=400" -o "$F"
  N=$(grep -c '^\[Event' "$F" || true)
  echo "$U: $N rated games since 2026-11-01"
  [ "$N" -ge 30 ] && ARGS+=(--pgn "$F" --player "$U") || echo "  too few, skipped"
done
[ ${#ARGS[@]} -gt 0 ] || { echo "no player with 30+ games; try other usernames"; exit 1; }
"$PY" -u -m student.engine_compare --student "$ST" "${ARGS[@]}" \
  --positions 30 --real-moves 300 --engine "$SF" --threads 8 \
  --out results/engine_compare_strong.json 2>&1 | tee results/engine_compare_strong.log
echo; echo "=== COPY EVERYTHING BELOW THIS LINE AND SEND IT TO CLAUDE ==="
grep -E "models loaded|^== |engine:|own moves:" results/engine_compare_strong.log
sed -n '/== OVERALL ==/,$p' results/engine_compare_strong.log
