"""Optional: label the benchmark positions with Stockfish, so report.py can split results into
non-trivial positions and the player's imperfect moves (what the friction engine cares about).

  brew install stockfish          # Mac;  Colab: apt-get install -y stockfish
  python label_positions.py --stockfish $(which stockfish) --depth 12

Per position (side-to-move view, centipawns, mates mapped to +-1500, everything clipped to +-1500):
  best, second  : the top two moves' scores (MultiPV 2)
  played        : the played move's score;   loss = best - played
  trivial       : only one legal move, or best - second >= 150 (one move is clearly forced)
  imperfect     : loss >= 50
Resumable. Uses the same positions as run_benchmark.py (same --min-ply/--per-game/--seed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

CLIP = 1500


def cp(score: chess.engine.PovScore, turn) -> int:
    s = score.pov(turn).score(mate_score=CLIP)
    return max(-CLIP, min(CLIP, s))


def label(engine, fen, move_uci, limit):
    b = chess.Board(fen)
    if b.legal_moves.count() == 1:
        return {"best": 0, "second": None, "played": 0, "loss": 0, "trivial": True, "imperfect": False}
    infos = engine.analyse(b, limit, multipv=2)
    best = cp(infos[0]["score"], b.turn)
    second = cp(infos[1]["score"], b.turn) if len(infos) > 1 else None
    pv_moves = [i["pv"][0].uci() for i in infos if i.get("pv")]
    if move_uci == pv_moves[0]:
        played = best
    elif len(pv_moves) > 1 and move_uci == pv_moves[1]:
        played = second
    else:
        info = engine.analyse(b, limit, root_moves=[chess.Move.from_uci(move_uci)])
        played = min(best, cp(info["score"], b.turn))
    loss = max(0, best - played)
    return {"best": best, "second": second, "played": played, "loss": loss,
            "trivial": second is not None and best - second >= 150, "imperfect": loss >= 50}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stockfish", required=True)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hash", type=int, default=256)
    p.add_argument("--testset", type=Path, default=Path("bench_data/testset.jsonl"))
    p.add_argument("--out", type=Path, default=Path("bench_results/sf_labels.jsonl"))
    p.add_argument("--max-games", type=int)
    p.add_argument("--min-ply", type=int, default=10)
    p.add_argument("--per-game", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    games = common.load_testset(a.testset, a.max_games)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in common.read_jsonl(a.out)}
    eng = chess.engine.SimpleEngine.popen_uci(a.stockfish)
    eng.configure({"Threads": a.threads, "Hash": a.hash})
    limit = chess.engine.Limit(depth=a.depth)
    try:
        with open(a.out, "a") as f:
            todo = [g for g in games if g["id"] not in done]
            for i, g in enumerate(todo, 1):
                plies = common.chosen_plies(g, a.min_ply, a.per_game, a.seed)
                facts = common.position_facts(g, plies)
                for ply in plies:
                    fa = facts[ply]
                    f.write(json.dumps({"id": g["id"], "ply": ply, **label(eng, fa["fen"], fa["move"], limit)}) + "\n")
                f.flush()
                if i % 25 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} games labelled", flush=True)
    finally:
        eng.quit()


if __name__ == "__main__":
    main()
