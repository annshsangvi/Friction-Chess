"""Prep tree: friction LINES worked out ahead of time, not one move at a time.

From a position where it is our move (the target player is the opponent), the tree looks several of our moves ahead:

  our turn    the v2 friction engine decides (sound moves only, same caps and calibrated risk as v2).
              At the root we keep the best `root_lines` sound moves: these are lines A, B, C.
              Deeper down we keep `inner_width` moves (1 = just v2's pick, which is the default).
  their turn  the opponent model (s6v2 + the player's own opening book) gives each reply a probability.
              We follow their likely replies (until `reply_mass` is covered, at most `max_replies`) while the
              branch is still at least `min_reach` likely from the root. Stockfish's best reply is always followed
              too, even when the model thinks it is unlikely: that is the "what if they play the critical move" branch.
              A side branch (less likely than `min_reach`, but at least `min_side`) is followed `side_moves` more
              of our moves, so a surprising reply still gets a short answer.

What a line is worth (all in win chance, our point of view, the same units as v2):
  friction  = sum over our decisions in the line of P(reaching it) x gain there
              (gain = win chance the opponent is expected to give away on their next move, v2's measure)
  errors    = sum of P(reaching it) x chance of a 15%+ error there  (expected serious mistakes along the line)
  value     = Stockfish win chance of the first move + friction

Ranking: rank="v2" (default, step 1) keeps v2's own order at every decision, so every move the tree recommends is
the move v2 would pick there: the tree adds instant answers and the lines, never a different move.
rank="tree" (step 2, an experiment) orders moves by line value instead. prep/tree_replay.py tests whether that
draws more real mistakes than v2 before anyone uses it.

The engine work is passed in as three functions, so the same code runs in the app, the command line and the test:
  decide(board)      -> v2 decision dict (Decision.to_dict(), optionally v2_web.summarise())
  replies(board)     -> {move: probability} from the opponent model
  best_reply(board)  -> Stockfish's best move for the side to move, or None
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import chess
import chess.pgn


@dataclass
class TreeSettings:
    our_moves: int = 5            # our decisions per line, root included (5 = about 10 half-moves)
    root_lines: int = 3           # lines A, B, C...
    inner_width: int = 1          # our moves kept at deeper decisions (1 = v2's pick only)
    reply_mass: float = 0.80      # follow their likeliest replies until this much probability ...
    max_replies: int = 4          # ... or this many
    min_reach: float = 0.05       # a branch less likely than this (from the root) becomes a side branch ...
    min_side: float = 0.01        # ... and is dropped below this
    side_moves: int = 2           # our decisions a side branch still gets
    include_best_reply: bool = True
    max_decisions: int = 400      # hard cap on v2 decisions per tree (each is a full v2 search)
    rank: str = "v2"              # "v2" = v2's order everywhere (step 1); "tree" = by line value (step 2)
    friction_weight: float = 1.0  # same meaning as in v2


class Budget(Exception):
    pass


class TreeBuilder:
    def __init__(self, decide: Callable[[chess.Board], dict], replies: Callable[[chess.Board], dict],
                 best_reply: Callable[[chess.Board], chess.Move | None] | None = None,
                 settings: TreeSettings | None = None, progress: Callable[[int, str], None] | None = None,
                 stop: Callable[[], bool] | None = None):
        self.decide, self.replies, self.best_reply = decide, replies, best_reply
        self.s = settings or TreeSettings()
        self.progress = progress
        self.stop = stop
        self.decisions = 0
        self._memo: dict[str, dict] = {}      # transpositions: same position + history -> same decision

    # ------------------------------------------------------------------ building
    def build(self, board: chess.Board, meta: dict | None = None) -> dict:
        t0 = time.time()
        root = self._ours(board.copy(), reach=1.0, moves_left=self.s.our_moves, root=True)
        tree = {"version": 1, "settings": asdict(self.s), "meta": meta or {},
                "root_fen": board.fen(), "root_moves": [m.uci() for m in board.move_stack],
                "decisions": self.decisions, "seconds": round(time.time() - t0, 1), "root": root}
        return tree

    def _decide(self, board: chess.Board) -> dict:
        key = board.fen() + "|" + " ".join(m.uci() for m in board.move_stack[-8:])
        if key not in self._memo:
            if self.stop and self.stop():
                raise Budget("stopped")
            if self.decisions >= self.s.max_decisions:
                raise Budget("decision cap")
            self._memo[key] = self.decide(board)
            self.decisions += 1
            if self.progress:
                self.progress(self.decisions, " ".join(_sans(board)[-6:]))
        return self._memo[key]

    def _ours(self, board: chess.Board, reach: float, moves_left: int, root: bool = False) -> dict | None:
        if moves_left <= 0 or board.is_game_over():
            return None
        try:
            d = self._decide(board)
        except Budget:
            if root:
                raise
            return None
        node = {"side": "us", "fen": board.fen(), "reach": round(reach, 4), "decision": _trim(d), "children": []}
        sound = [c for c in d["candidates"] if c.get("sound")]
        sound.sort(key=lambda c: c["score"], reverse=True)          # v2's order (its pick is first)
        keep = sound[: self.s.root_lines if root else self.s.inner_width]
        for c in keep:
            b = board.copy(); b.push(chess.Move.from_uci(c["uci"]))
            node["children"].append({"uci": c["uci"], "san": c["san"],
                                     "them": self._theirs(b, reach, moves_left - 1)})
        _score(node, self.s)
        return node

    def _theirs(self, board: chess.Board, reach: float, moves_left: int) -> dict | None:
        if moves_left <= 0 or board.is_game_over():
            return None
        dist = self.replies(board)
        ranked = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        follow: list[tuple[chess.Move, float, str]] = []
        mass = 0.0
        for m, p in ranked:
            if mass >= self.s.reply_mass or len(follow) >= self.s.max_replies:
                break
            follow.append((m, p, "likely")); mass += p
        if self.s.include_best_reply and self.best_reply:
            bm = self.best_reply(board)
            if bm is not None and all(bm != m for m, _, _ in follow):
                follow.append((bm, dist.get(bm, 0.0), "critical"))
            for i, (m, p, k) in enumerate(follow):
                if m == bm:
                    follow[i] = (m, p, k + ",best")
        node = {"side": "them", "fen": board.fen(), "reach": round(reach, 4), "children": [],
                "covered": round(sum(p for _, p, _ in follow), 4)}
        for m, p, kind in follow:
            r = reach * p
            if r >= self.s.min_reach:
                left = moves_left
            elif r >= self.s.min_side or "best" in kind:
                left = min(moves_left, self.s.side_moves)
                kind += ",side"
            else:
                continue
            b = board.copy(); b.push(m)
            node["children"].append({"uci": m.uci(), "san": board.san(m), "prob": round(p, 4), "kind": kind,
                                     "us": self._ours(b, r, left)})
        return node


def _sans(board: chess.Board) -> list[str]:
    b = chess.Board()
    out = []
    for m in board.move_stack:
        out.append(b.san(m)); b.push(m)
    return out


def _trim(d: dict) -> dict:
    """What the tree keeps of a v2 decision (the app shows it as if v2 had just run)."""
    keep = ("move", "san", "best", "seconds", "risk", "risk_prob", "blunder_prob", "gain", "cost_wp", "cost_cp",
            "eval_cp", "same_as_best", "best_risk_prob", "context", "fen", "side")
    out = {k: d[k] for k in keep if k in d}
    out["candidates"] = [{k: c.get(k) for k in ("san", "uci", "cp", "cp_loss", "wp", "wp_loss", "gain", "blunder_prob",
                                                  "risk", "risk_prob", "risk_band", "score", "sound", "replies")}
                         for c in d["candidates"]]
    return out


def _cand(node: dict, uci: str) -> dict:
    return next(c for c in node["decision"]["candidates"] if c["uci"] == uci)


def _risk(c: dict) -> float:
    r = c.get("risk_prob", c.get("risk"))
    return c["blunder_prob"] if r is None else r


def _score(node: dict, s: TreeSettings) -> None:
    """Fill line values bottom-up (children are already scored). Value of a reply-node child = its expectation."""
    for ch in node["children"]:
        c = _cand(node, ch["uci"])
        fr, er = c["gain"], _risk(c)
        them = ch["them"]
        if them:
            for rc in them["children"]:
                us = rc["us"]
                if us and us.get("best_line"):
                    fr += rc["prob"] * us["best_line"]["friction"]
                    er += rc["prob"] * us["best_line"]["errors"]
        ch["friction"] = round(fr, 4)                     # expected win chance they give away along this line
        ch["errors"] = round(er, 4)                       # expected serious mistakes along this line
        ch["value"] = round(c["wp"] + s.friction_weight * fr, 5)
        ch["v2_score"] = c["score"]
    order = sorted(node["children"], key=lambda ch: ch["value" if s.rank == "tree" else "v2_score"], reverse=True)
    node["children"] = order
    for i, ch in enumerate(order):
        ch["line"] = chr(ord("A") + i) if i < 26 else str(i)
    node["best_line"] = ({"uci": order[0]["uci"], "friction": order[0]["friction"], "errors": order[0]["errors"]}
                         if order else None)


# ---------------------------------------------------------------------- using a tree
class PrepTree:
    """A built tree, indexed by position so the app can answer instantly while the game follows it."""

    def __init__(self, tree: dict):
        self.tree = tree
        self.ours: dict[str, dict] = {}
        self._walk(tree["root"])

    @classmethod
    def load(cls, path) -> "PrepTree":
        with open(path) as f:
            return cls(json.load(f))

    def save(self, path) -> None:
        with open(path, "w") as f:
            json.dump(self.tree, f)

    @staticmethod
    def key(fen: str) -> str:
        return " ".join(fen.split()[:4])           # position without move counters

    def _walk(self, node: dict | None) -> None:
        if not node:
            return
        if node["side"] == "us":
            self.ours.setdefault(self.key(node["fen"]), node)
            for ch in node["children"]:
                self._walk(ch["them"])
        else:
            for ch in node["children"]:
                self._walk(ch["us"])

    def node(self, board: chess.Board) -> dict | None:
        return self.ours.get(self.key(board.fen()))

    def recommend(self, board: chess.Board, depth: int = 12) -> dict | None:
        """Our move here from the tree, with every line from this position. None = the game has left the tree."""
        n = self.node(board)
        if not n or not n["children"]:
            return None
        lines = [line_summary(board, ch, depth) for ch in n["children"]]
        return {"move": n["children"][0]["uci"], "san": n["children"][0]["san"], "lines": lines,
                "decision": n["decision"], "reach": n["reach"]}

    def stats(self) -> dict:
        return {"our_positions": len(self.ours), "decisions": self.tree.get("decisions"),
                "seconds": self.tree.get("seconds"), "settings": self.tree.get("settings")}


def line_summary(board: chess.Board, ch: dict, depth: int = 12) -> dict:
    """One line: its first move, its value, the main line (their likeliest reply, our answer, ...) and the
    other replies the tree has prepared at their first turn."""
    b = board.copy()
    pv, prob = [], 1.0
    cur = ch
    while cur and len(pv) < depth:
        pv.append(_num(b, first=not pv) + cur["san"]); b.push(chess.Move.from_uci(cur["uci"]))
        them = cur["them"]
        if not them or not them["children"]:
            break
        r = max(them["children"], key=lambda x: x["prob"])
        pv.append(_num(b) + r["san"] + f" ({round(100 * r['prob'])}%)"); b.push(chess.Move.from_uci(r["uci"]))
        prob *= r["prob"]
        us = r["us"]
        cur = us["children"][0] if us and us["children"] else None
    branches = []
    if ch["them"]:
        for r in sorted(ch["them"]["children"], key=lambda x: x["prob"], reverse=True):
            ans = r["us"]["children"][0]["san"] if r["us"] and r["us"]["children"] else None
            branches.append({"san": r["san"], "prob": r["prob"], "kind": r["kind"], "answer": ans})
    return {"line": ch["line"], "uci": ch["uci"], "san": ch["san"], "value": ch["value"], "friction": ch["friction"],
            "errors": ch["errors"], "v2_score": ch["v2_score"], "main_line": " ".join(pv), "main_line_prob": round(prob, 4),
            "branches": branches}


def _num(b: chess.Board, first: bool = False) -> str:
    if b.turn == chess.WHITE:
        return f"{b.fullmove_number}. "
    return f"{b.fullmove_number}... " if first else ""


def all_decisions(tree: dict) -> list[tuple[list[str], dict]]:
    """(moves from the root, decision) for every one of our decisions in the tree."""
    out = []

    def walk(node, path):
        if not node:
            return
        if node["side"] == "us":
            out.append((path, node["decision"]))
            for ch in node["children"]:
                walk(ch["them"], path + [ch["uci"]])
        else:
            for ch in node["children"]:
                walk(ch["us"], path + [ch["uci"]])
    walk(tree["root"], [])
    return out


def _comment(node, text: str) -> None:
    """python-chess 1.x: node.comment; 2.x: node.comments (a list)."""
    if hasattr(node, "comments"):
        node.comments = [text]
    else:
        node.comment = text


def to_pgn(tree: dict, headers: dict | None = None) -> str:
    """The whole tree as one PGN with variations (opens in any chess program: Lichess study, ChessBase, ...)."""
    game = chess.pgn.Game()
    for k, v in (headers or {}).items():
        game.headers[k] = str(v)
    node = game
    for u in tree["root_moves"]:
        node = node.add_variation(chess.Move.from_uci(u))
    if tree["root_moves"]:
        _comment(node, "Prep tree starts here.")

    def add_ours(gnode, tnode):
        for ch in tnode["children"]:
            v = gnode.add_variation(chess.Move.from_uci(ch["uci"]))
            c = _cand(tnode, ch["uci"])
            text = f"risk {round(100 * _risk(c), 1)}%, cost {round(100 * c['wp_loss'], 1)}%"
            if tnode is tree["root"]:
                text = f"Line {ch['line']}: {text}, line friction {round(100 * ch['friction'], 1)}%"
            _comment(v, text)
            if ch["them"]:
                add_theirs(v, ch["them"])

    def add_theirs(gnode, tnode):
        for r in sorted(tnode["children"], key=lambda x: x["prob"], reverse=True):
            v = gnode.add_variation(chess.Move.from_uci(r["uci"]))
            _comment(v, f"{round(100 * r['prob'])}%" + (" (Stockfish's best)" if "best" in r["kind"] else ""))
            if r["us"]:
                add_ours(v, r["us"])

    add_ours(node, tree["root"])
    return str(game)
