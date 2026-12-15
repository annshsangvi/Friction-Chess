"""Build prep trees of friction lines against one player (offline; overnight is fine).

  # one position, from the start of the game (we are the side to move after these moves)
  python -m prep.build_tree --pgn AV959_combined.pgn --player AV959 --moves "e4 c5"
  # one position from one of their games (game number as the app lists it, half-moves played)
  python -m prep.build_tree --pgn AV959_combined.pgn --player AV959 --game 812 --ply 6
  # their repertoire: the 10 positions they reach most often after 4 half-moves (our move there)
  python -m prep.build_tree --pgn AV959_combined.pgn --player AV959 --common 10 --at-ply 4 --max-hours 9

Each tree is saved in results/prep/<player>/ as .json (the app loads these), .pgn (all lines as variations: open it
in Lichess study or any chess program) and .md (the ranked lines in words). Finished trees are skipped on a re-run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import v2_web  # noqa: E402
from prep.prep_tree import Budget, PrepTree, TreeBuilder, TreeSettings, line_summary, to_pgn  # noqa: E402


def parse_moves(text: str | None) -> chess.Board:
    b = chess.Board()
    for tok in (text or "").replace(",", " ").split():
        if tok[0].isdigit() and tok.rstrip(".").isdigit():
            continue
        tok = tok.split(".")[-1]
        try:
            b.push_uci(tok)
        except ValueError:
            b.push_san(tok)
    return b


def common_positions(an: v2_web.V2Analyzer, pgn: str, player: str, n: int, at_ply: int) -> list[tuple[chess.Board, int]]:
    """The positions the player reaches most often at about `at_ply` half-moves where it is OUR move (theirs next)."""
    pg = an.games(pgn, player)
    count: Counter = Counter()
    example: dict[str, chess.Board] = {}
    for g, color in zip(pg.games, pg.colors):
        b = g.board()
        moves = list(g.mainline_moves())
        for i, m in enumerate(moves):
            if len(b.move_stack) >= at_ply and b.turn != color:
                break
            b.push(m)
        else:
            continue
        k = PrepTree.key(b.fen())
        count[k] += 1
        example.setdefault(k, b.copy())
    return [(example[k], c) for k, c in count.most_common(n)]


def describe(tree: dict, board: chess.Board, player: str) -> str:
    rec = PrepTree(tree).recommend(board)
    sans = []
    b = chess.Board()
    for m in board.move_stack:
        sans.append(b.san(m)); b.push(m)
    out = [f"# Prep tree vs {player}", "",
           f"Position after: {' '.join(sans) or '(start)'}  ({'White' if board.turn else 'Black'} to move: you)",
           f"{tree['decisions']} friction decisions, {tree['seconds']:.0f} s. "
           f"Line friction = expected win chance {player} gives away along the line; errors = expected serious "
           f"mistakes (15%+ win chance) along it.", ""]
    for ln in rec["lines"]:
        out.append(f"## Line {ln['line']}: {ln['san']}   (line friction {100 * ln['friction']:.1f}%, "
                   f"errors {ln['errors']:.2f})")
        out.append(f"Main line ({100 * ln['main_line_prob']:.0f}% likely all the way): {ln['main_line']}")
        for br in ln["branches"]:
            tag = " (Stockfish's best)" if "best" in br["kind"] else ""
            out.append(f"  - if {br['san']} ({100 * br['prob']:.0f}%){tag}: {br['answer'] or '(end of tree)'}")
        out.append("")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", required=True, help="the player's combined PGN")
    ap.add_argument("--player", required=True)
    ap.add_argument("--moves", help="position = these moves from the start (SAN or UCI)")
    ap.add_argument("--game", type=int, help="position from this game (index as the app lists it) ...")
    ap.add_argument("--ply", type=int, default=0, help="... after this many half-moves")
    ap.add_argument("--common", type=int, default=0, help="build trees for the N positions they reach most often")
    ap.add_argument("--at-ply", type=int, default=4, help="--common: after about this many half-moves")
    ap.add_argument("--opp-elo", type=int, help="the player's rating (default: their median)")
    ap.add_argument("--my-elo", type=int, help="your rating (default: same)")
    ap.add_argument("--tc", help="time control, e.g. 180+2 (default: none given)")
    ap.add_argument("--depth", default="fast", choices=list(v2_web.DEPTHS), help="v2 root search, as in the app")
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "prep"))
    ap.add_argument("--stockfish")
    for f in TreeSettings.__dataclass_fields__.values():
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default) if not isinstance(f.default, bool)
                        else (lambda x: x.lower() in ("1", "true", "yes")), default=f.default)
    a = ap.parse_args(argv)
    settings = TreeSettings(**{k: getattr(a, k) for k in TreeSettings.__dataclass_fields__})

    pgn = Path(a.pgn).expanduser().resolve()
    an = v2_web.V2Analyzer(folder=pgn.parent, stockfish=a.stockfish, background=False)
    try:
        if a.common:
            roots = common_positions(an, pgn.name, a.player, a.common, a.at_ply)
        elif a.game is not None:
            roots = [(an.position(pgn.name, a.player, a.game, a.ply).board, 1)]
        else:
            roots = [(parse_moves(a.moves), 1)]
        opp_elo = a.opp_elo or an.games(pgn.name, a.player).median_elo
        kw = dict(pgn=pgn.name, player=a.player, opp_elo=opp_elo, my_elo=a.my_elo or opp_elo, tc=a.tc, depth=a.depth)
        out = Path(a.out) / a.player
        out.mkdir(parents=True, exist_ok=True)
        t_start = time.time()
        for i, (board, seen) in enumerate(roots):
            if board.is_game_over():
                continue
            sans = chess.Board().variation_san(board.move_stack) if board.move_stack else "start"
            sig = json.dumps([board.fen(), kw, asdict(settings)], sort_keys=True, default=str)
            slug = hashlib.sha1(sig.encode()).hexdigest()[:10]
            path = out / f"tree_{len(board.move_stack):02d}ply_{slug}.json"
            if path.exists():
                print(f"[{i + 1}/{len(roots)}] already built: {path.name}")
                continue
            if a.max_hours and time.time() - t_start > a.max_hours * 3600:
                print(f"Stopped after {a.max_hours} hours; run the same command again to continue."); break
            print(f"[{i + 1}/{len(roots)}] {sans}  (seen in {seen} of their games)", flush=True)
            t0 = time.time()
            stop_at = t_start + a.max_hours * 3600 if a.max_hours else None
            b = TreeBuilder(
                decide=lambda bb: an.analyse(bb, **kw),
                replies=lambda bb: an.reply_probs(bb, **kw),
                best_reply=lambda bb: an.best_reply(bb),
                settings=settings,
                progress=lambda n, where: print(f"    decision {n}: {where}  [{time.time() - t0:.0f}s]", flush=True),
                stop=(lambda: time.time() > stop_at) if stop_at else None)
            try:
                tree = b.build(board, meta={**kw, "seen": seen, "built": time.strftime("%Y-%m-%d %H:%M")})
            except Budget:
                print("Stopped (time limit); this tree was not finished and will be redone next run."); break
            PrepTree(tree).save(path)
            path.with_suffix(".pgn").write_text(to_pgn(tree, {"Event": f"Prep vs {a.player}", "White": "?", "Black": "?",
                                                              "Annotator": "Friction Chess prep tree"}) + "\n")
            md = describe(tree, board, a.player)
            path.with_suffix(".md").write_text(md + "\n")
            print(md, flush=True)
    finally:
        an.close()


if __name__ == "__main__":
    main()
