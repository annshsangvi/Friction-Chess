"""Opponent repertoire tree for Friction Chess v3.

Built from ONE player's games (pass the training split only), separately for
the games where they had White and where they had Black. Positions are keyed
by EPD (FEN without move counters), so transpositions merge.

For every position we store how many of the player's games passed through it
("visits", once per game) and which move was played next from it, by whoever
was to move. A position is IN BOOK for this player when it was reached in at
least `min_visits` of their games.

Engine-facing API:
    tree.info(board)                -> BookInfo (in book?, visits, familiarity 0..1, usual moves)
    tree.earliest_exit(board, mvs)  -> first move in `mvs` after which the player is out of book

CLI:  python opening_tree.py --pgn ../AV959_combined.pgn --player AV959
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from dataclasses import dataclass, field

import chess
import chess.pgn


@dataclass
class Node:
    visits: int = 0
    moves: Counter = field(default_factory=Counter)   # uci -> games that played it from here


@dataclass
class BookInfo:
    in_book: bool
    visits: int
    familiarity: float                    # visits / (visits + min_visits): 0 = never seen, ->1 = very well known
    top_moves: list[tuple[str, float]]    # (uci, share) of what was played from here, most common first


class OpeningTree:
    def __init__(self, color: chess.Color, min_visits: int = 3, max_ply: int = 40):
        self.color, self.min_visits, self.max_ply = color, min_visits, max_ply
        self.nodes: dict[str, Node] = {}
        self._games: list[tuple[list[str], list[str]]] = []   # (position keys, uci moves) per game

    # --- building -----------------------------------------------------------
    @classmethod
    def from_games(cls, games, color: chess.Color, min_visits: int = 3, max_ply: int = 40):
        """`games`: a pgn_data.PlayerGames (use the training split)."""
        t = cls(color, min_visits, max_ply)
        for g, c in zip(games.games, games.colors):
            if c == color:
                t.add_game(g)
        return t

    def add_game(self, game: chess.pgn.Game) -> None:
        board, keys, ucis, seen = game.board(), [], [], set()
        for ply, mv in enumerate(game.mainline_moves()):
            if ply >= self.max_ply:
                break
            key = board.epd()
            keys.append(key); ucis.append(mv.uci())
            if key not in seen:                      # count a position once per game
                seen.add(key)
                n = self.nodes.setdefault(key, Node())
                n.visits += 1
                n.moves[mv.uci()] += 1
            board.push(mv)
        self._games.append((keys, ucis))

    @property
    def n_games(self) -> int:
        return len(self._games)

    # --- engine-facing queries ----------------------------------------------
    def info(self, board: chess.Board) -> BookInfo:
        n = self.nodes.get(board.epd())
        if n is None:
            return BookInfo(False, 0, 0.0, [])
        total = sum(n.moves.values()) or 1
        top = [(u, c / total) for u, c in n.moves.most_common(5)]
        return BookInfo(n.visits >= self.min_visits, n.visits,
                        n.visits / (n.visits + self.min_visits), top)

    def info_after(self, board: chess.Board, move: chess.Move) -> BookInfo:
        b = board.copy(); b.push(move)
        return self.info(b)

    def earliest_exit(self, board: chess.Board, moves) -> chess.Move | None:
        """First move in `moves` (caller's order, e.g. best score first) after
        which the position is out of the player's book, or None."""
        for m in moves:
            if not self.info_after(board, m).in_book:
                return m
        return None

    # --- statistics for the report --------------------------------------------
    def book_plies(self, min_visits: int | None = None) -> list[int]:
        """Per game: number of plies (from the start) that stayed in book."""
        th = min_visits or self.min_visits
        out = []
        for keys, _ in self._games:
            j = 0
            while j < len(keys) and self.nodes[keys[j]].visits >= th:
                j += 1
            out.append(j)
        return out

    def exit_points(self):
        """Most common last-book positions: (count, example line SAN, who left: 'player'|'opponent')."""
        c, example, who = Counter(), {}, {}
        for keys, ucis in self._games:
            j = 0
            while j < len(keys) and self.nodes[keys[j]].visits >= self.min_visits:
                j += 1
            if j == 0 or j >= len(keys):
                continue
            k = keys[j - 1]
            c[k] += 1
            if k not in example:
                b = chess.Board()
                mvs = [chess.Move.from_uci(u) for u in ucis[:j - 1]]
                example[k] = b.variation_san(mvs) if mvs else "(start)"
                who[k] = "player" if (j - 1) % 2 == (0 if self.color == chess.WHITE else 1) else "opponent"
        return [(n, example[k], who[k]) for k, n in c.most_common()]

    def main_lines(self, branches: int = 3, max_ply: int = 24) -> list[tuple[int, str]]:
        """Most common lines from the start: top `branches` first moves, each
        continued by the most common move while still in book."""
        lines = []
        root = self.nodes.get(chess.Board().epd())
        if not root:
            return lines
        for first, cnt in root.moves.most_common(branches):
            b = chess.Board(); mvs = []
            m = chess.Move.from_uci(first)
            while len(mvs) < max_ply:
                mvs.append(m); b.push(m)
                n = self.nodes.get(b.epd())
                if not n or n.visits < self.min_visits or not n.moves:
                    break
                m = chess.Move.from_uci(n.moves.most_common(1)[0][0])
            lines.append((cnt, chess.Board().variation_san(mvs)))
        return lines


def build_trees(games, min_visits: int = 3, max_ply: int = 40) -> dict[chess.Color, OpeningTree]:
    return {c: OpeningTree.from_games(games, c, min_visits, max_ply) for c in (chess.WHITE, chess.BLACK)}


def summary(trees: dict[chess.Color, OpeningTree], player: str) -> str:
    out = [f"Repertoire of {player} (training games only; in book = position seen in >= "
           f"{trees[chess.WHITE].min_visits} games)"]
    for color, name in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        t = trees[color]
        out += ["", f"== As {name}: {t.n_games} games =="]
        if not t.n_games:
            continue
        for th in (2, 3, 5):
            bp = t.book_plies(th)
            out.append(f"  stays in book (seen >= {th} games): mean {statistics.mean(bp):.1f} plies, "
                       f"median {statistics.median(bp):.0f}, "
                       f"share still in book after 10 plies {sum(x >= 10 for x in bp) / len(bp):.0%}, "
                       f"after 20 plies {sum(x >= 20 for x in bp) / len(bp):.0%}")
        out.append("  most common lines:")
        for n, line in t.main_lines():
            out.append(f"    {n:>4} games  {line}")
        out.append("  where they usually leave theory (last book position, example line):")
        for n, line, who in t.exit_points()[:8]:
            out.append(f"    {n:>4} games  {line}   [{who} deviates next]")
    return "\n".join(out)


def main() -> None:
    import _v2path  # noqa: F401
    from pgn_data import load_player_games
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--player", required=True)
    ap.add_argument("--min-visits", type=int, default=3)
    ap.add_argument("--max-ply", type=int, default=40)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    args = ap.parse_args()
    train = load_player_games(args.pgn, args.player).split(args.test_fraction)[0]
    print(summary(build_trees(train, args.min_visits, args.max_ply), args.player))


if __name__ == "__main__":
    main()
