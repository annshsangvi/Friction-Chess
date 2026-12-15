"""Phase 4: Lightweight Interactive Web GUI for Friction Chess.

Single-file Flask application using python-chess's built-in SVG board
renderer, live weakness-profile loading, adjustable Discomfort Weight,
and real-time engine telemetry.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import chess.svg
from flask import Flask, Response, jsonify, render_template_string, request, stream_with_context
from werkzeug.exceptions import HTTPException

from advisor import recommend_moves
from download_opponent import download_and_profile_opponent
from friction_engine import STRICT_MAX_CPL_LOSS, load_weakness_profile, select_friction_move
from stockfish_wrapper import StockfishEvaluator
import v2_web
from prep.prep_tree import Budget, PrepTree, TreeBuilder, TreeSettings, to_pgn

app = Flask(__name__)

WORKSPACE_DIR = Path(__file__).resolve().parent


class GameSession:
    """Thread-safe in-memory state for the local single-user game."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.board = chess.Board()
        self.human_color: chess.Color = chess.WHITE
        self.profile_path: str = "weakness_profile.json"
        self.profile: dict[str, Any] | None = None
        self.discomfort_weight: float = 100.0
        self.max_eval_drop_cp: int = 50
        self.depth: int = 12
        self.num_candidates: int = 5
        self.last_telemetry: dict[str, Any] | None = None
        self.last_recommendations: dict[str, Any] | None = None
        self.advisor_mode: bool = False
        self.ai_enabled: bool = False
        self.san_history: list[str] = []
        self._evaluator: StockfishEvaluator | None = None
        # v2 engine: s6v2 student as the opponent model, targeting the player whose PGN is loaded
        self.engine_version: str = "v2"
        self.v2 = v2_web.V2Analyzer(WORKSPACE_DIR)
        self.v2_cfg: dict[str, Any] = {"pgn": "", "player": "", "opp_elo": None, "my_elo": None, "tc": None,
                                       "depth": v2_web.DEFAULT_DEPTH, "opp_clock": None, "my_clock": None,
                                       "player_color": None, "game": None, "ply": None}
        self.last_v2: dict[str, Any] | None = None
        # prep trees (prep/prep_tree.py): lines worked out ahead; the app answers from them while the game follows them
        self.prep_trees: list[PrepTree] = []
        self.prep_job: dict[str, Any] = {"running": False}
        self._prep_stop = threading.Event()
        self._load_default_profile()

    def _load_default_profile(self) -> None:
        profiles = _list_profile_files()
        if profiles:
            chosen = "weakness_profile.json" if "weakness_profile.json" in profiles else profiles[0]
            self.profile_path = chosen
            self.profile = load_weakness_profile(WORKSPACE_DIR / chosen)
        else:
            self.profile_path = ""
            self.profile = None

    def get_evaluator(self) -> StockfishEvaluator:
        if self._evaluator is None:
            self._evaluator = StockfishEvaluator()
            self._evaluator.open()
        return self._evaluator

    def ensure_profile(self, path_str: str | None = None) -> dict[str, Any]:
        if path_str:
            candidate = Path(path_str)
            if not candidate.is_absolute():
                candidate = WORKSPACE_DIR / candidate
            self.profile = load_weakness_profile(candidate)
            self.profile_path = path_str
        elif self.profile is None:
            self._load_default_profile()
            if self.profile is None:
                raise FileNotFoundError(
                    "No *_profile.json found. Run pgn_profiler.py or download an opponent first."
                )
        return self.profile

    def push_move(self, move: chess.Move) -> None:
        san = self.board.san(move)
        self.board.push(move)
        self.san_history.append(san)
        # clocks from a loaded game only describe that exact position
        self.v2_cfg["opp_clock"] = self.v2_cfg["my_clock"] = None

    def run_v2(self) -> dict[str, Any]:
        c = self.v2_cfg
        self.last_v2 = self.v2.analyse(
            self.board, pgn=c["pgn"] or None, player=c["player"] or None, opp_elo=c["opp_elo"],
            my_elo=c["my_elo"], tc=c["tc"], depth=c["depth"], opp_clock=c["opp_clock"], my_clock=c["my_clock"])
        return self.last_v2

    def v2_kwargs(self) -> dict[str, Any]:
        c = self.v2_cfg
        return dict(pgn=c["pgn"] or None, player=c["player"] or None, opp_elo=c["opp_elo"], my_elo=c["my_elo"],
                    tc=c["tc"], depth=c["depth"], opp_clock=c["opp_clock"], my_clock=c["my_clock"])

    def prefetch_v2(self) -> None:
        """Start the v2 analysis of what you will probably ask next, in the background, while you think.

        Our side = the engine's side when it plays for you (auto-play), else the side playing AGAINST the loaded
        player, else whoever is to move. On our turn: this position first, then the positions after our friction
        move and their likeliest replies. On their turn: the positions after their likeliest replies.
        When you are stepping through one of their games, the next position in that game where it is our turn too.
        """
        board = self.board
        if self.engine_version != "v2" or board.is_game_over():
            return
        c = self.v2_cfg
        sig = (board.fen(), tuple(board.move_stack[-8:]), tuple(sorted((k, str(v)) for k, v in c.items())),
               self.ai_enabled, self.human_color, (self.last_v2 or {}).get("move"))
        if sig == getattr(self, "_prefetch_sig", None):
            return
        self._prefetch_sig = sig
        if self.ai_enabled:
            ours = not self.human_color
        elif c.get("player_color") in ("white", "black"):
            ours = c["player_color"] != "white"     # chess.WHITE is True
        else:
            ours = board.turn
        kw = self.v2_kwargs()
        items: list[tuple[chess.Board, dict[str, Any], int]] = []
        if board.turn == ours:
            items.append((board, kw, 0))
            done = self.v2.cached(board, **kw)
            if done:
                after = board.copy()
                after.push(chess.Move.from_uci(done["move"]))
                items.append((after, {**kw, "opp_clock": None, "my_clock": None}, 3))
        else:
            items.append((board, kw, 3))
        # stepping through one of their games: the next position in it where it is our turn, as the slider loads it
        if c.get("game") is not None and c.get("pgn") and c.get("player"):
            try:
                ply = len(board.move_stack)
                for nxt in (ply + 1, ply + 2):
                    pos = self.v2.position(c["pgn"], c["player"], int(c["game"]), nxt)
                    if len(pos.board.move_stack) != nxt or pos.board.move_stack[:ply] != board.move_stack:
                        break
                    if pos.board.turn == ours:
                        items.insert(1, (pos.board, {**kw, "opp_elo": pos.opp_elo or c["opp_elo"], "my_elo": pos.my_elo,
                                                     "tc": pos.tc, "opp_clock": pos.opp_clock,
                                                     "my_clock": pos.my_clock}, 0))
                        break
            except Exception:
                pass
        self.v2.prefetch(items)

    # ------------------------------------------------------------------ prep trees
    def prep_recommend(self, board: chess.Board | None = None) -> dict[str, Any] | None:
        """The tree's move and lines for this position, from the newest loaded tree that has it; None = not in a tree."""
        board = board or self.board
        for t in reversed(self.prep_trees):
            rec = t.recommend(board)
            if rec:
                rec["tree"] = t.tree.get("meta", {}).get("name")
                return rec
        return None

    def start_prep(self, settings: TreeSettings) -> None:
        if self.prep_job.get("running"):
            raise RuntimeError("A prep tree is already being built: stop it first.")
        board = self.board.copy()
        if board.is_game_over():
            raise ValueError("The game is over in this position.")
        root_kw = self.v2_kwargs()
        kw = {**root_kw, "opp_clock": None, "my_clock": None}     # as the app asks after a move is made
        root_fen = board.fen()
        self._prep_stop.clear()
        job = self.prep_job = {"running": True, "decisions": 0, "where": "", "error": None, "started": time.time(),
                               "max": settings.max_decisions, "file": None}

        def decide(b: chess.Board) -> dict[str, Any]:
            return self.v2.analyse(b, **(root_kw if b.fen() == root_fen else kw))

        def progress(n: int, where: str) -> None:
            job.update(decisions=n, where=where)

        def run() -> None:
            try:
                tb = TreeBuilder(decide, lambda b: self.v2.reply_probs(b, **kw), self.v2.best_reply, settings,
                                 progress=progress, stop=self._prep_stop.is_set)
                name = f"{kw['player'] or 'general'} after {' '.join(self.san_history[-6:]) or 'start'}"
                tree = tb.build(board, meta={**kw, "name": name, "built": time.strftime("%Y-%m-%d %H:%M")})
                pt = PrepTree(tree)
                out = WORKSPACE_DIR / "results" / "prep" / (kw["player"] or "general")
                out.mkdir(parents=True, exist_ok=True)
                f = out / f"app_{time.strftime('%Y%m%d_%H%M%S')}.json"
                pt.save(f)
                f.with_suffix(".pgn").write_text(to_pgn(tree, {"Event": name}) + "\n")
                self.prep_trees.append(pt)
                job["file"] = str(f.relative_to(WORKSPACE_DIR))
            except Budget:
                job["error"] = "Stopped before the tree was finished (nothing saved)."
            except Exception as exc:
                traceback.print_exc()
                job["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                job["running"] = False
                job["seconds"] = round(time.time() - job["started"])

        threading.Thread(target=run, name="prep-tree", daemon=True).start()

    def load_prep(self) -> int:
        """Load every saved tree for the current player (results/prep/<player>/*.json)."""
        player = self.v2_cfg.get("player") or "general"
        folder = WORKSPACE_DIR / "results" / "prep" / player
        paths = sorted(folder.glob("*.json")) if folder.is_dir() else []
        trees = []
        for p in paths:
            t = PrepTree.load(p)
            t.tree.setdefault("meta", {}).setdefault("name", p.stem)
            trees.append(t)
        self.prep_trees = trees
        return len(trees)

    def run_engine_turn(self) -> None:
        if self.board.is_game_over() or self.board.turn == self.human_color:
            return
        if self.engine_version == "v2":
            rec = self.prep_recommend()
            if rec:        # the game is following a prep tree: play its move at once (same move as v2's pick)
                self.last_v2 = {**rec["decision"], "played": True, "from_cache": True, "from_tree": True}
                self.push_move(chess.Move.from_uci(rec["move"]))
                return
            result = self.run_v2()
            result["played"] = True
            self.push_move(chess.Move.from_uci(result["move"]))
            return
        profile = self.ensure_profile()
        evaluator = self.get_evaluator()
        decision = select_friction_move(
            self.board,
            profile,
            evaluator,
            num_candidates=self.num_candidates,
            depth=self.depth,
            discomfort_weight=self.discomfort_weight,
            max_eval_drop_cp=self.max_eval_drop_cp,
        )
        self.push_move(decision.chosen.scored_move.move)
        self.last_telemetry = {
            **decision.to_dict(),
            "matched_traits": {
                k: round(v, 4) for k, v in decision.chosen.matched_traits.items()
            },
        }

    def refresh_recommendations(self) -> None:
        if self.board.is_game_over():
            self.last_recommendations = None
            return
        profile = self.ensure_profile()
        evaluator = self.get_evaluator()
        decision, ranked = recommend_moves(
            self.board,
            profile,
            evaluator,
            num_candidates=self.num_candidates,
            depth=self.depth,
            discomfort_weight=self.discomfort_weight,
            max_eval_drop_cp=self.max_eval_drop_cp,
        )
        self.last_recommendations = {
            **decision.to_dict(),
            "ranked": [c.to_dict() for c in ranked],
        }


def _list_profile_files() -> list[str]:
    return sorted(p.name for p in WORKSPACE_DIR.glob("*_profile.json"))


SESSION = GameSession()


def _game_status(board: chess.Board) -> str:
    if board.is_checkmate():
        winner = "Black" if board.turn == chess.WHITE else "White"
        return f"Checkmate — {winner} wins!"
    if board.is_stalemate():
        return "Draw by stalemate."
    if board.is_insufficient_material():
        return "Draw by insufficient material."
    if board.can_claim_fifty_moves():
        return "Draw (50-move rule)."
    if board.is_repetition():
        return "Draw by repetition."
    turn = "White" if board.turn == chess.WHITE else "Black"
    check_note = " (Check!)" if board.is_check() else ""
    return f"{turn} to move{check_note}"


# python-chess 1.x has chess.svg.Arrow; 2.x moved it to chess.pgn.Arrow. Plain (from, to) tuples work in both.
_ARROW_CLS = getattr(chess.svg, "Arrow", None) or getattr(chess.pgn, "Arrow", None)


def _arrow(mv: chess.Move, color: str) -> Any:
    if _ARROW_CLS is None:
        return (mv.from_square, mv.to_square)
    return _ARROW_CLS(mv.from_square, mv.to_square, color=color)


def _render_state(selected_sq: int | None = None, error: str | None = None) -> dict[str, Any]:
    board = SESSION.board
    last_move = board.peek() if board.move_stack else None
    check_sq = board.king(board.turn) if board.is_check() else None

    squares_highlight: dict[int, str] = {}
    if selected_sq is not None and 0 <= selected_sq < 64:
        squares_highlight[selected_sq] = "#f6f669cc"
        for m in board.legal_moves:
            if m.from_square == selected_sq:
                squares_highlight[m.to_square] = "#90ee9099"

    v2_result = SESSION.last_v2
    arrows = []
    if v2_result and v2_result.get("fen") == board.fen():
        try:
            mv = chess.Move.from_uci(v2_result["move"])
            arrows.append(_arrow(mv, "#38bdf8cc"))
            if not v2_result["same_as_best"]:
                best = next(c for c in v2_result["candidates"] if c["san"] == v2_result["best"])
                arrows.append(_arrow(chess.Move.from_uci(best["uci"]), "#94a3b866"))
        except Exception:      # arrows are decoration: never let them break the board
            arrows = []

    prep = None
    try:
        prep = SESSION.prep_recommend(board) if SESSION.prep_trees and not board.is_game_over() else None
        if prep:
            arrows.append(_arrow(chess.Move.from_uci(prep["move"]), "#22c55ecc"))
    except Exception:
        traceback.print_exc()

    svg_markup = chess.svg.board(
        board,
        orientation=SESSION.human_color,
        lastmove=last_move,
        arrows=arrows,
        check=check_sq,
        fill=squares_highlight,
        coordinates=False,
        size=520,
    )

    legal_moves_uci = [m.uci() for m in board.legal_moves]

    v2_ready = False
    if SESSION.engine_version == "v2":
        try:
            SESSION.prefetch_v2()       # think ahead in the background while you look at the board
            v2_ready = not board.is_game_over() and SESSION.v2.cached(board, **SESSION.v2_kwargs()) is not None
        except Exception:
            traceback.print_exc()

    return {
        "svg": svg_markup,
        "fen": board.fen(),
        "human_color": "white" if SESSION.human_color == chess.WHITE else "black",
        "orientation": "white" if SESSION.human_color == chess.WHITE else "black",
        "turn": "white" if board.turn == chess.WHITE else "black",
        "is_game_over": board.is_game_over(),
        "status": _game_status(board),
        "history": SESSION.san_history,
        "profile_path": SESSION.profile_path,
        "profile_player": (SESSION.profile or {}).get("player", "Not loaded"),
        "available_profiles": _list_profile_files(),
        "discomfort_weight": SESSION.discomfort_weight,
        "max_eval_drop_cp": SESSION.max_eval_drop_cp,
        "telemetry": SESSION.last_telemetry,
        "recommendations": SESSION.last_recommendations,
        "advisor_mode": SESSION.advisor_mode,
        "ai_enabled": SESSION.ai_enabled,
        "legal_moves": legal_moves_uci,
        "engine_version": SESSION.engine_version,
        "v2_cfg": SESSION.v2_cfg,
        "v2_result": v2_result,
        "v2_ready": v2_ready,
        "v2_pgns": v2_web.list_pgns(WORKSPACE_DIR),
        "prep": prep,
        "prep_job": SESSION.prep_job,
        "prep_trees": len(SESSION.prep_trees),
        "error": error,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Friction Chess — Live Prototype</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --good: #4ade80;
      --warn: #fbbf24;
      --bad: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    h1 { margin: 0 0 14px; font-size: 1.35rem; font-weight: 700; }
    .layout {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 22px;
      max-width: 1180px;
      margin: 0 auto;
      align-items: start;
    }
    @media (max-width: 920px) {
      .layout { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }
    .board-wrap {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 10px;
    }
    .board-grid {
      display: grid;
      grid-template-columns: 20px 520px;
      grid-template-rows: 520px 20px;
      gap: 4px;
      align-items: center;
      justify-items: center;
      user-select: none;
    }
    .ranks {
      display: grid;
      grid-template-rows: repeat(8, 1fr);
      height: 520px;
      width: 20px;
      font-size: 12px;
      color: var(--muted);
      text-align: center;
    }
    .ranks span { display: flex; align-items: center; justify-content: center; }
    .files {
      grid-column: 2;
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      width: 520px;
      font-size: 12px;
      color: var(--muted);
      text-align: center;
    }
    #board-svg {
      width: 520px;
      height: 520px;
      cursor: pointer;
      border-radius: 4px;
      overflow: hidden;
      box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }
    .status-bar {
      width: 100%;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-weight: 600;
      padding: 8px 12px;
      background: #0b1220;
      border-radius: 6px;
      border: 1px solid var(--border);
    }
    .controls {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-bottom: 14px;
    }
    .control-group {
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 0.85rem;
    }
    .control-group.full { grid-column: 1 / -1; }
    label { color: var(--muted); font-size: 0.8rem; }
    select, input[type="text"], button {
      background: #0b1220;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 0.9rem;
    }
    button {
      cursor: pointer;
      font-weight: 600;
      transition: background 0.15s;
    }
    button.primary { background: #0284c7; border-color: #0369a1; }
    button.primary:hover { background: #0369a1; }
    button:hover { background: #1e293b; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
    .slider-row { display: flex; align-items: center; gap: 10px; }
    .slider-row input[type="range"] { flex: 1; }
    .badge {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
    }
    .badge.safe { background: rgba(74, 222, 128, 0.18); color: var(--good); }
    .badge.unsafe { background: rgba(248, 113, 113, 0.18); color: var(--bad); }
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin: 10px 0 14px;
    }
    .metric-box {
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
    }
    .metric-box .lbl { font-size: 0.72rem; color: var(--muted); }
    .metric-box .val { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
      margin-top: 8px;
    }
    th, td {
      text-align: left;
      padding: 6px 8px;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-weight: 600; }
    tr.chosen-row { background: rgba(56, 189, 248, 0.12); }
    .traits {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }
    .trait-pill {
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 0.76rem;
      color: var(--accent);
    }
    .history-box {
      margin-top: 12px;
      padding: 8px 10px;
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.82rem;
      max-height: 90px;
      overflow-y: auto;
      color: var(--muted);
    }
    .error-banner {
      display: none;
      background: rgba(248, 113, 113, 0.16);
      border: 1px solid var(--bad);
      color: #fecaca;
      padding: 8px 12px;
      border-radius: 6px;
      margin-bottom: 10px;
      font-size: 0.88rem;
    }
    .move-input-row { display: flex; gap: 8px; width: 100%; }
    .move-input-row input { flex: 1; }
    .badge.low { background: rgba(148, 163, 184, 0.18); color: var(--muted); }
    .badge.medium { background: rgba(251, 191, 36, 0.18); color: var(--warn); }
    .badge.high { background: rgba(74, 222, 128, 0.18); color: var(--good); }
    .notice { font-size: 0.82rem; color: var(--warn); margin: 6px 0; }
    .hint { font-size: 0.78rem; color: var(--muted); margin-top: 8px; line-height: 1.4; }
    input[type="number"] { background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px 8px; width:100%; }
  </style>
</head>
<body>
  <div class="layout">
    <div class="card board-wrap">
      <div class="status-bar">
        <span id="status-text">Loading...</span>
        <span id="opponent-label" style="font-size:0.8rem;color:var(--muted);"></span>
      </div>
      <div id="error-banner" class="error-banner"></div>
      <div class="board-grid">
        <div class="ranks" id="ranks-labels"></div>
        <div id="board-svg"></div>
        <div class="files" id="files-labels"></div>
      </div>
      <div class="move-input-row">
        <input type="text" id="move-text" placeholder="Type move (e.g. e4, Nf3, e2e4) or click squares" />
        <select id="promo-select" title="Pawn promotion piece">
          <option value="q">Promo: Queen</option>
          <option value="r">Promo: Rook</option>
          <option value="b">Promo: Bishop</option>
          <option value="n">Promo: Knight</option>
        </select>
        <button id="send-move-btn">Play</button>
      </div>
    </div>

    <div style="display:flex;flex-direction:column;gap:16px;">
      <div class="card">
        <h1>Friction Chess Controls</h1>
        <div class="controls">
          <div class="control-group">
            <label for="color-select">Play As</label>
            <select id="color-select">
              <option value="white">White</option>
              <option value="black">Black</option>
            </select>
          </div>
          <div class="control-group full">
            <label for="engine-select">Engine for auto-play</label>
            <select id="engine-select">
              <option value="v2">v2: s6v2 opponent model (recommended)</option>
              <option value="v1">v1: weakness profile (old)</option>
            </select>
          </div>
          <div class="control-group">
            <label for="profile-select">Weakness Profile JSON (v1 only)</label>
            <select id="profile-select"></select>
          </div>
          <div class="control-group full">
            <label>Discomfort Weight: <strong id="weight-val">100</strong> cp</label>
            <div class="slider-row">
              <input type="range" id="weight-slider" min="0" max="300" step="10" value="100" />
            </div>
          </div>
          <div class="control-group full">
            <label>Safety Threshold (Max Eval Drop): <strong id="drop-val">50</strong> cp</label>
            <div class="slider-row">
              <input type="range" id="drop-slider" min="10" max="50" step="5" value="50" />
            </div>
          </div>
        </div>
        <div class="btn-row" style="align-items:center;">
          <button class="primary" id="new-game-btn">New Game</button>
          <button id="undo-btn">Undo Move</button>
          <button id="recommend-btn">Get Friction Recommendations</button>
        </div>
        <div class="btn-row" style="margin-top:10px;gap:16px;">
          <label style="display:flex;align-items:center;gap:6px;font-size:0.85rem;color:var(--text);cursor:pointer;">
            <input type="checkbox" id="ai-toggle" />
            Auto-play Engine Opponent
          </label>
          <label style="display:flex;align-items:center;gap:6px;font-size:0.85rem;color:var(--text);cursor:pointer;">
            <input type="checkbox" id="advisor-toggle" />
            Auto-Advisor Mode
          </label>
        </div>
        <div style="margin-top:12px;padding-top:12px;border-top:1px solid var(--border);">
          <label for="dl-username">Download &amp; Profile Opponent (Lichess + Chess.com)</label>
          <div class="move-input-row" style="margin-top:4px;">
            <input type="text" id="dl-username" placeholder="Enter opponent username (e.g. DrNykterstein)" />
            <button id="dl-btn" class="primary">Download &amp; Profile</button>
          </div>
          <div id="dl-status" style="margin-top:6px;font-size:0.82rem;color:var(--accent);display:none;"></div>
        </div>
      </div>


      <div class="card" id="v2-card">
        <h1 style="font-size:1.1rem;">v2 Friction Engine</h1>
        <div class="controls">
          <div class="control-group">
            <label for="v2-pgn">Player's games (PGN)</label>
            <select id="v2-pgn"></select>
          </div>
          <div class="control-group">
            <label for="v2-player">Player username</label>
            <input type="text" id="v2-player" placeholder="as in the PGN" />
          </div>
          <div class="control-group full">
            <div class="btn-row"><button id="v2-load-games">Load games</button>
              <span id="v2-games-info" style="font-size:0.8rem;color:var(--muted);align-self:center;"></span></div>
          </div>
          <div class="control-group full">
            <label for="v2-game">Game (newest first)</label>
            <select id="v2-game"></select>
          </div>
          <div class="control-group full">
            <label>Position: after <strong id="v2-ply-val">0</strong> half-moves</label>
            <div class="slider-row">
              <button id="v2-ply-prev" title="One half-move back">&lsaquo;</button>
              <input type="range" id="v2-ply" min="0" max="0" value="0" />
              <button id="v2-ply-next" title="One half-move forward">&rsaquo;</button>
            </div>
          </div>
          <div class="control-group">
            <label for="v2-opp-elo">Player's rating</label>
            <input type="number" id="v2-opp-elo" />
          </div>
          <div class="control-group">
            <label for="v2-my-elo">Your rating</label>
            <input type="number" id="v2-my-elo" />
          </div>
          <div class="control-group">
            <label for="v2-tc">Time control (e.g. 180+2)</label>
            <input type="text" id="v2-tc" placeholder="unknown" />
          </div>
          <div class="control-group">
            <label for="v2-depth">Search</label>
            <select id="v2-depth">
              <option value="fast">Quick (depth 14, as tested; a few seconds)</option>
              <option value="normal">Normal (depth 18, about 4x slower)</option>
              <option value="deep">Deep (depth 22, slow)</option>
            </select>
          </div>
        </div>
        <div class="btn-row"><button class="primary" id="v2-analyze">Find friction move</button>
          <span id="v2-ready" style="font-size:0.8rem;color:var(--muted);align-self:center;"></span></div>
        <div id="v2-notice" class="notice" style="display:none;"></div>
        <div id="v2-result" style="display:none;">
          <div class="metrics-grid">
            <div class="metric-box"><div class="lbl">Friction move</div><div class="val" id="v2-move">-</div></div>
            <div class="metric-box"><div class="lbl">Stockfish best</div><div class="val" id="v2-best">-</div></div>
            <div class="metric-box"><div class="lbl">Risk for them</div><div class="val" id="v2-risk">-</div></div>
            <div class="metric-box"><div class="lbl">Cost to you</div><div class="val" id="v2-cost">-</div></div>
          </div>
          <div id="v2-summary" style="font-size:0.84rem;"></div>
          <table>
            <thead><tr><th>Move</th><th>Sound</th><th>Cost</th><th>Their blunder chance</th><th>Expected gain</th><th>Their likely replies</th></tr></thead>
            <tbody id="v2-candidates"></tbody>
          </table>
          <div class="hint">Risk = chance the player's reply throws away 15% or more of their winning chances, from the
            s6v2 model plus their own opening habits in the PGN, calibrated on real games when
            models/risk_calibration.json exists. Low / medium / high bands: in tests on top players' games the real
            mistake rates were about 0.4% / 2.6% / 11.7%.
            Cost = winning chances you give up versus Stockfish's best move (capped at 3% and 50 centipawns).
            Blue arrow: friction move. Grey arrow: Stockfish best.</div>
        </div>
      </div>

      <div class="card" id="prep-card">
        <h1 style="font-size:1.1rem;">Prep tree: friction lines</h1>
        <div class="hint" style="margin-top:0;">Works out lines ahead from this position (you to move): at your turns
          the v2 friction move, at the player's turns their likely replies plus Stockfish's best reply. While the
          game stays in the tree, the next move shows up at once (green arrow). If they leave it, the v2 engine
          takes over as usual. A tree takes about 10 to 40 minutes; you can keep using the app meanwhile.</div>
        <div class="btn-row" style="margin-top:8px;">
          <button class="primary" id="prep-build">Build prep tree from here</button>
          <button id="prep-stop">Stop</button>
          <button id="prep-load">Load saved trees</button>
        </div>
        <div class="controls" style="margin-top:6px;">
          <div class="control-group"><label for="prep-moves">Your moves per line</label><input type="number" id="prep-moves" value="5" min="1" max="8" /></div>
          <div class="control-group"><label for="prep-lines">Lines (A, B, C...)</label><input type="number" id="prep-lines" value="3" min="1" max="6" /></div>
        </div>
        <div id="prep-status" style="font-size:0.84rem;color:var(--muted);margin-top:6px;"></div>
        <div id="prep-lines-box" style="display:none;margin-top:8px;"></div>
      </div>

      <div class="card" id="advisor-card" style="display:none;">
        <h1 style="font-size:1.1rem;">Advisor Recommendations (Your Turn)</h1>
        <div id="advisor-summary" style="font-size:0.84rem;color:var(--muted);margin-bottom:8px;"></div>
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Move</th>
              <th>Status</th>
              <th>Eval</th>
              <th>Drop</th>
              <th>Discomfort</th>
              <th>Total</th>
            </tr>
          </thead>
          <tbody id="advisor-body"></tbody>
        </table>
      </div>

      <div class="card">
        <h1 style="font-size:1.1rem;">Engine Telemetry (Last Move)</h1>
        <div id="telemetry-empty" style="color:var(--muted);font-size:0.88rem;">
          Make a move (or start as Black) to see the Friction Engine's live move breakdown.
        </div>
        <div id="telemetry-body" style="display:none;">
          <div class="metrics-grid">
            <div class="metric-box">
              <div class="lbl">Chosen Move</div>
              <div class="val" id="t-move">—</div>
            </div>
            <div class="metric-box">
              <div class="lbl">Objective Eval</div>
              <div class="val" id="t-eval">—</div>
            </div>
            <div class="metric-box">
              <div class="lbl">Discomfort</div>
              <div class="val" id="t-discomfort">—</div>
            </div>
            <div class="metric-box">
              <div class="lbl">Total Friction</div>
              <div class="val" id="t-total">—</div>
            </div>
          </div>
          <div style="font-size:0.8rem;color:var(--muted);">Matched Weakness Traits:</div>
          <div class="traits" id="t-traits"></div>
          <table>
            <thead>
              <tr>
                <th>Move</th>
                <th>Status</th>
                <th>Eval</th>
                <th>Drop</th>
                <th>Discomfort</th>
                <th>Total</th>
              </tr>
            </thead>
            <tbody id="t-candidates"></tbody>
          </table>
        </div>
        <div class="history-box" id="move-history">Moves: (none)</div>
      </div>
    </div>
  </div>

  <script>
    let state = null;
    let selectedSquare = null;
    let busy = false;

    const boardSvg = document.getElementById("board-svg");
    const statusText = document.getElementById("status-text");
    const opponentLabel = document.getElementById("opponent-label");
    const errorBanner = document.getElementById("error-banner");
    const profileSelect = document.getElementById("profile-select");
    const colorSelect = document.getElementById("color-select");
    const weightSlider = document.getElementById("weight-slider");
    const weightVal = document.getElementById("weight-val");
    const dropSlider = document.getElementById("drop-slider");
    const dropVal = document.getElementById("drop-val");
    const promoSelect = document.getElementById("promo-select");
    const moveText = document.getElementById("move-text");

    function squareNameFromClick(ev) {
      const rect = boardSvg.getBoundingClientRect();
      const x = Math.max(0, Math.min(rect.width - 1, ev.clientX - rect.left));
      const y = Math.max(0, Math.min(rect.height - 1, ev.clientY - rect.top));
      const col = Math.floor((x / rect.width) * 8);
      const row = Math.floor((y / rect.height) * 8);
      const isWhite = state.orientation === "white";
      const fileIdx = isWhite ? col : 7 - col;
      const rankIdx = isWhite ? 7 - row : row;
      return "abcdefgh"[fileIdx] + String(rankIdx + 1);
    }

    function renderLabels() {
      const isWhite = state.orientation === "white";
      const ranks = isWhite ? [8,7,6,5,4,3,2,1] : [1,2,3,4,5,6,7,8];
      const files = isWhite ? ["a","b","c","d","e","f","g","h"] : ["h","g","f","e","d","c","b","a"];
      document.getElementById("ranks-labels").innerHTML = ranks.map(r => `<span>${r}</span>`).join("");
      document.getElementById("files-labels").innerHTML = files.map(f => `<span>${f}</span>`).join("");
    }

    function formatHistory(moves) {
      if (!moves || moves.length === 0) return "Moves: (none)";
      const parts = [];
      for (let i = 0; i < moves.length; i += 2) {
        const num = Math.floor(i / 2) + 1;
        parts.push(`${num}. ${moves[i]}${moves[i + 1] ? " " + moves[i + 1] : ""}`);
      }
      return parts.join("  ");
    }

    function renderState(nextState) {
      state = nextState;
      boardSvg.innerHTML = state.svg;
      renderLabels();
      statusText.textContent = state.status;
      opponentLabel.textContent = state.engine_version === "v2"
        ? `Target: ${(state.v2_cfg && state.v2_cfg.player) || "general model"}` : `Target: ${state.profile_player}`;

      if (state.error) {
        errorBanner.style.display = "block";
        errorBanner.textContent = state.error;
      } else {
        errorBanner.style.display = "none";
      }

      // Sync profile dropdown with all discovered *_profile.json files
      const currentVal = state.profile_path;
      profileSelect.innerHTML = "";
      const list = state.available_profiles || [];
      if (list.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No *_profile.json found";
        profileSelect.appendChild(opt);
      } else {
        for (const name of list) {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          if (name === currentVal) opt.selected = true;
          profileSelect.appendChild(opt);
        }
      }

      colorSelect.value = state.human_color;
      weightSlider.value = state.discomfort_weight;
      weightVal.textContent = Math.round(state.discomfort_weight);
      dropSlider.value = state.max_eval_drop_cp;
      dropVal.textContent = state.max_eval_drop_cp;
      document.getElementById("advisor-toggle").checked = Boolean(state.advisor_mode);
      document.getElementById("ai-toggle").checked = Boolean(state.ai_enabled);

      document.getElementById("move-history").textContent = formatHistory(state.history);
      renderV2(state, null);
      renderPrep(state.prep, state.prep_job, state.prep_trees);

      const t = state.telemetry;
      if (!t) {
        document.getElementById("telemetry-empty").style.display = "block";
        document.getElementById("telemetry-body").style.display = "none";
      } else {
        document.getElementById("telemetry-empty").style.display = "none";
        document.getElementById("telemetry-body").style.display = "block";
        document.getElementById("t-move").textContent = t.chosen_move;
        document.getElementById("t-eval").textContent = t.chosen_eval;
        document.getElementById("t-discomfort").textContent = t.discomfort_metric.toFixed(3);
        document.getElementById("t-total").textContent = t.total_score.toFixed(1);

        const traitsDiv = document.getElementById("t-traits");
        traitsDiv.innerHTML = Object.entries(t.matched_traits || {})
          .map(([k, v]) => `<span class="trait-pill">${k}: ${v.toFixed(3)}</span>`)
          .join("");

        const tbody = document.getElementById("t-candidates");
        tbody.innerHTML = (t.candidates || []).map(c => {
          const chosen = c.uci === t.chosen_uci ? "chosen-row" : "";
          const badge = c.is_safe
            ? `<span class="badge safe">SAFE</span>`
            : `<span class="badge unsafe">UNSAFE</span>`;
          return `<tr class="${chosen}">
            <td><strong>${c.san}</strong></td>
            <td>${badge}</td>
            <td>${c.score_str}</td>
            <td>${c.eval_drop_cp}cp</td>
            <td>${c.discomfort_metric.toFixed(3)}</td>
            <td>${c.total_score.toFixed(1)}</td>
          </tr>`;
        }).join("");
      }

      const rec = state.recommendations;
      const advisorCard = document.getElementById("advisor-card");
      if (!rec) {
        advisorCard.style.display = "none";
      } else {
        advisorCard.style.display = "block";
        document.getElementById("advisor-summary").textContent =
          `Top recommendation: ${rec.chosen_move} (Total=${rec.total_score.toFixed(1)}, Eval=${rec.chosen_eval}, Discomfort=${rec.discomfort_metric.toFixed(3)})`;
        const abody = document.getElementById("advisor-body");
        abody.innerHTML = (rec.ranked || []).map((c, idx) => {
          const chosen = c.uci === rec.chosen_uci ? "chosen-row" : "";
          const badge = c.is_safe
            ? `<span class="badge safe">SAFE</span>`
            : `<span class="badge unsafe">UNSAFE</span>`;
          return `<tr class="${chosen}">
            <td>#${idx + 1}</td>
            <td><strong>${c.san}</strong></td>
            <td>${badge}</td>
            <td>${c.score_str}</td>
            <td>${c.eval_drop_cp}cp</td>
            <td>${c.discomfort_metric.toFixed(3)}</td>
            <td>${c.total_score.toFixed(1)}</td>
          </tr>`;
        }).join("");
      }
    }

    async function apiPost(url, payload) {
      busy = true;
      statusText.textContent = "Engine thinking...";
      try {
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload || {})
        });
        const data = await res.json().catch(() => ({ error: `Server error ${res.status} (details in the Terminal)` }));
        selectedSquare = null;
        if (data.svg) renderState(data); else showError(data.error || `Server error ${res.status}`);
      } catch (e) {
        showError(`Could not reach the app: ${e}. Is the Terminal running it still open?`);
      } finally {
        busy = false;
      }
    }

    function showError(msg) {
      errorBanner.style.display = "block";
      errorBanner.textContent = msg;
      if (state) statusText.textContent = state.status;
      const n = document.getElementById("v2-notice");
      if (n) { n.style.display = "block"; n.textContent = msg; }
    }

    async function getState(url) {
      try {
        const res = await fetch(url);
        const data = await res.json().catch(() => ({ error: `Server error ${res.status}` }));
        if (data.svg) renderState(data); else showError(data.error || `Server error ${res.status}`);
      } catch (e) { showError(`Could not reach the app: ${e}`); }
    }

    async function loadInitial() {
      await getState("/api/state");
    }

    boardSvg.addEventListener("click", async (ev) => {
      if (busy || !state || state.is_game_over) return;
      if (state.ai_enabled && state.turn !== state.human_color) return;
      const sq = squareNameFromClick(ev);

      if (!selectedSquare) {
        selectedSquare = sq;
        await getState(`/api/state?selected=${encodeURIComponent(sq)}`);
        return;
      }

      if (selectedSquare === sq) {
        selectedSquare = null;
        await getState("/api/state");
        return;
      }

      const baseUci = selectedSquare + sq;
      const promoUci = baseUci + promoSelect.value;
      const moveStr = state.legal_moves.includes(promoUci) ? promoUci : baseUci;

      if (!state.legal_moves.includes(moveStr)) {
        selectedSquare = sq;
        await getState(`/api/state?selected=${encodeURIComponent(sq)}`);
        return;
      }

      await apiPost("/api/move", {
        move: moveStr,
        ai_enabled: document.getElementById("ai-toggle").checked,
      });
    });

    document.getElementById("send-move-btn").addEventListener("click", async () => {
      const val = moveText.value.trim();
      if (!val || busy) return;
      moveText.value = "";
      await apiPost("/api/move", {
        move: val,
        ai_enabled: document.getElementById("ai-toggle").checked,
      });
    });

    moveText.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") document.getElementById("send-move-btn").click();
    });

    document.getElementById("new-game-btn").addEventListener("click", () => {
      apiPost("/api/new_game", {
        human_color: colorSelect.value,
        profile_path: profileSelect.value,
        discomfort_weight: Number(weightSlider.value),
        max_eval_drop_cp: Number(dropSlider.value),
        ai_enabled: document.getElementById("ai-toggle").checked,
      });
    });

    document.getElementById("undo-btn").addEventListener("click", () => {
      apiPost("/api/undo", {});
    });

    document.getElementById("recommend-btn").addEventListener("click", () => {
      apiPost("/api/recommend", {});
    });

    async function pushSettings() {
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile_path: profileSelect.value,
          discomfort_weight: Number(weightSlider.value),
          max_eval_drop_cp: Number(dropSlider.value),
          advisor_mode: document.getElementById("advisor-toggle").checked,
          ai_enabled: document.getElementById("ai-toggle").checked,
          engine_version: document.getElementById("engine-select").value,
        }),
      }).then(r => r.json()).then(renderState);
    }

    document.getElementById("advisor-toggle").addEventListener("change", pushSettings);
    document.getElementById("ai-toggle").addEventListener("change", pushSettings);

    const dlBtn = document.getElementById("dl-btn");
    const dlUser = document.getElementById("dl-username");
    const dlStatus = document.getElementById("dl-status");

    dlBtn.addEventListener("click", () => {
      const username = dlUser.value.trim();
      if (!username || busy) return;
      busy = true;
      dlBtn.disabled = true;
      dlStatus.style.display = "block";
      dlStatus.style.color = "var(--accent)";
      dlStatus.textContent = `Starting download for '${username}'...`;

      const es = new EventSource(`/api/download_opponent_stream?username=${encodeURIComponent(username)}`);
      es.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "status") {
          dlStatus.textContent = msg.message;
        } else if (msg.type === "done") {
          es.close();
          busy = false;
          dlBtn.disabled = false;
          dlStatus.style.color = "var(--good)";
          dlStatus.textContent = `Profile updated successfully! (${msg.summary.games_analyzed} games analyzed: Lichess ${msg.summary.lichess_games}, Chess.com ${msg.summary.chesscom_games})`;
          renderState(msg.state);
        } else if (msg.type === "error") {
          es.close();
          busy = false;
          dlBtn.disabled = false;
          dlStatus.style.color = "var(--bad)";
          dlStatus.textContent = msg.message;
        }
      };
      es.onerror = () => {
        es.close();
        busy = false;
        dlBtn.disabled = false;
        dlStatus.style.color = "var(--bad)";
        dlStatus.textContent = "Download connection failed.";
      };
    });

    dlUser.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") dlBtn.click();
    });

    weightSlider.addEventListener("input", () => {
      weightVal.textContent = weightSlider.value;
    });
    weightSlider.addEventListener("change", pushSettings);

    dropSlider.addEventListener("input", () => {
      dropVal.textContent = dropSlider.value;
    });
    dropSlider.addEventListener("change", pushSettings);
    profileSelect.addEventListener("change", pushSettings);


    // ------------------------------------------------------------------ v2 engine
    const v2 = {
      pgn: document.getElementById("v2-pgn"), player: document.getElementById("v2-player"),
      game: document.getElementById("v2-game"), ply: document.getElementById("v2-ply"),
      plyVal: document.getElementById("v2-ply-val"), oppElo: document.getElementById("v2-opp-elo"),
      myElo: document.getElementById("v2-my-elo"), tc: document.getElementById("v2-tc"),
      depth: document.getElementById("v2-depth"), notice: document.getElementById("v2-notice"),
      info: document.getElementById("v2-games-info"),
    };
    let v2Games = [];
    let v2Synced = false;
    const pct = x => (100 * x).toFixed(1) + "%";
    const esc = t => String(t ?? "").replace(/[&<>"]/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[ch]));

    function v2Cfg() {
      return { pgn: v2.pgn.value, player: v2.player.value.trim(), opp_elo: v2.oppElo.value, my_elo: v2.myElo.value,
               tc: v2.tc.value, depth: v2.depth.value };
    }

    function renderV2(s, notice) {
      document.getElementById("engine-select").value = s.engine_version;
      const c = s.v2_cfg || {};
      if (!v2Synced || v2.pgn.options.length !== (s.v2_pgns || []).length + 1) {
        v2.pgn.innerHTML = `<option value="">(none: general model only)</option>` +
          (s.v2_pgns || []).map(p => `<option value="${esc(p)}">${esc(p)}</option>`).join("");
        v2.pgn.value = c.pgn || "";
        v2.player.value = c.player || "";
        v2.depth.value = c.depth || "fast";
        v2Synced = true;
      }
      if (c.opp_elo != null) v2.oppElo.value = c.opp_elo;
      if (c.my_elo != null) v2.myElo.value = c.my_elo;
      if (c.tc != null) v2.tc.value = c.tc;
      showV2Ready(s.v2_ready, null);
      notice = notice || s.error;
      v2.notice.style.display = notice ? "block" : "none";
      v2.notice.textContent = notice || "";

      const r = s.v2_result;
      const box = document.getElementById("v2-result");
      if (!r || (r.fen !== s.fen && !r.played)) { box.style.display = "none"; return; }
      box.style.display = "block";
      document.getElementById("v2-move").textContent = r.san;
      document.getElementById("v2-best").textContent = r.best;
      document.getElementById("v2-risk").innerHTML = `<span class="badge ${r.risk}">${r.risk.toUpperCase()}</span> ${pct(r.risk_prob)}`;
      document.getElementById("v2-cost").textContent = r.same_as_best ? "none" : pct(r.cost_wp);
      const who = r.context.player || "the opponent";
      document.getElementById("v2-summary").textContent = (r.played ? "Engine played: " : "") + (r.same_as_best
        ? `${r.san} is also Stockfish's best move, and the most testing sound move against ${who}.`
        : `${r.san} gives ${who} a ${pct(r.risk_prob)} chance of a serious mistake (Stockfish's ${r.best}: ${pct(r.best_risk_prob)}), for ${pct(r.cost_wp)} of winning chances. Ratings ${r.context.opp_elo} vs ${r.context.my_elo}.`)
        + ` Search ${r.seconds}s` + (r.from_cache ? ", done in the background before you asked." : ".")
        + (r.context.calibrated ? "" : " (Raw model forecast: no risk calibration file found.)");
      document.getElementById("v2-candidates").innerHTML = r.candidates.map(cd => {
        const chosen = cd.uci === r.move ? "chosen-row" : "";
        const sound = cd.sound ? `<span class="badge safe">YES</span>` : `<span class="badge unsafe">NO</span>`;
        const risk = cd.sound ? `<span class="badge ${cd.risk_band}">${pct(cd.risk_prob)}</span>` : "-";
        const reps = (cd.replies || []).slice(0, 4).map(x => `${esc(x.san)} ${Math.round(100 * x.prob)}%`).join(", ");
        return `<tr class="${chosen}"><td><strong>${esc(cd.san)}</strong></td><td>${sound}</td><td>${pct(cd.wp_loss)}</td>
          <td>${risk}</td><td>${cd.sound ? pct(cd.gain) : "-"}</td><td style="color:var(--muted)">${reps}</td></tr>`;
      }).join("");
    }

    function fillGames(data) {
      v2Games = data.games || [];
      v2.info.textContent = data.error ? data.error : `${data.count} games, median rating ${data.median_elo ?? "?"}`;
      v2.game.innerHTML = v2Games.map(g =>
        `<option value="${g.idx}">${esc(g.date)}  ${g.color === "white" ? "vs" : "as Black vs"} ${esc(g.opponent)}  ${esc(g.result)}  (${esc(g.tc)})</option>`).join("");
      setPlyRange();
    }

    function setPlyRange() {
      const g = v2Games.find(x => String(x.idx) === v2.game.value);
      v2.ply.max = g ? g.plies : 0;
      if (Number(v2.ply.value) > Number(v2.ply.max)) v2.ply.value = v2.ply.max;
      v2.plyVal.textContent = v2.ply.value;
    }

    async function v2Post(url, payload) {
      const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      return res.json().catch(() => ({ error: `Server error ${res.status} (details in the Terminal)` }));
    }

    async function loadV2Position() {
      if (!v2.game.value || busy) return;
      busy = true;
      try {
        const data = await v2Post("/api/v2/position", { ...v2Cfg(), opp_elo: "", my_elo: "", tc: "",
                                                        game: Number(v2.game.value), ply: Number(v2.ply.value) });
        selectedSquare = null;
        if (data.svg) { renderState(data); renderV2(data, data.notice); } else showError(data.error || "Server error");
      } catch (e) { showError(`Could not reach the app: ${e}`); } finally { busy = false; }
    }

    document.getElementById("v2-load-games").addEventListener("click", async () => {
      v2.info.textContent = "Reading games...";
      const data = await v2Post("/api/v2/games", { pgn: v2.pgn.value, player: v2.player.value.trim() });
      if (data.v2_cfg) { v2.player.value = data.v2_cfg.player; if (data.v2_cfg.opp_elo != null) v2.oppElo.value = data.v2_cfg.opp_elo; }
      fillGames(data);
      if (v2Games.length) { v2.ply.value = Math.min(20, v2.ply.max); v2.plyVal.textContent = v2.ply.value; loadV2Position(); }
    });
    v2.pgn.addEventListener("change", () => { v2.player.value = v2.pgn.value.replace(/_combined\\.pgn$|\\.pgn$/, ""); });
    v2.game.addEventListener("change", () => { setPlyRange(); loadV2Position(); });
    v2.ply.addEventListener("input", () => { v2.plyVal.textContent = v2.ply.value; });
    v2.ply.addEventListener("change", loadV2Position);
    document.getElementById("v2-ply-prev").addEventListener("click", () => { v2.ply.value = Math.max(0, Number(v2.ply.value) - 1); v2.plyVal.textContent = v2.ply.value; loadV2Position(); });
    document.getElementById("v2-ply-next").addEventListener("click", () => { v2.ply.value = Math.min(Number(v2.ply.max), Number(v2.ply.value) + 1); v2.plyVal.textContent = v2.ply.value; loadV2Position(); });

    // The server analyses likely next positions in the background; show when this one is ready.
    function showV2Ready(ready, pending) {
      const el = document.getElementById("v2-ready");
      if (!el) return;
      el.textContent = ready ? "Ready: worked out in the background, click for an instant answer."
        : (pending ? "Working on it in the background..." : "");
    }
    setInterval(async () => {
      if (busy || document.hidden || document.getElementById("engine-select").value !== "v2") return;
      try {
        const r = await fetch("/api/v2/ready");
        if (r.ok) { const d = await r.json(); showV2Ready(d.ready, d.pending); }
      } catch (e) { /* server restarting: ignore */ }
    }, 2000);

    document.getElementById("v2-analyze").addEventListener("click", async () => {
      if (busy) { showError("Still busy with the last request: wait a moment and click again."); return; }
      const btn = document.getElementById("v2-analyze");
      btn.disabled = true; btn.textContent = "Thinking...";
      try { await apiPost("/api/v2/analyze", v2Cfg()); }
      finally { btn.disabled = false; btn.textContent = "Find friction move"; }
    });

    document.getElementById("engine-select").addEventListener("change", pushSettings);

    // ---------------------------------------------------------------- prep tree
    function renderPrep(rec, job, trees) {
      const st = document.getElementById("prep-status");
      job = job || {};
      let msg = trees ? `${trees} tree(s) loaded. ` : "";
      if (job.running) msg += `Building: ${job.decisions} of up to ${job.max} friction decisions (${esc(job.where)})...`;
      else if (job.error) msg += job.error;
      else if (job.file) msg += `Finished in ${job.seconds}s, saved to ${esc(job.file)} (.pgn next to it opens in any chess program).`;
      if (trees && !rec) msg += " This position is not in a loaded tree: use the v2 engine above.";
      st.textContent = msg;
      const box = document.getElementById("prep-lines-box");
      if (!rec) { box.style.display = "none"; return; }
      box.style.display = "block";
      const who = (state.v2_cfg && state.v2_cfg.player) || "the opponent";
      box.innerHTML = `<div style="margin-bottom:6px;"><strong>Tree says: play ${esc(rec.san)}</strong> (line ${esc(rec.lines[0].line)}).</div>` +
        rec.lines.map(l => `<div style="border-top:1px solid var(--border);padding:6px 0;">
          <div><strong>Line ${esc(l.line)}: ${esc(l.san)}</strong>
            <span style="color:var(--muted)">friction along the line ${pct(l.friction)}, expected serious mistakes by ${esc(who)} ${l.errors.toFixed(2)}</span></div>
          <div style="font-size:0.82rem;">${esc(l.main_line)} <span style="color:var(--muted)">(${pct(l.main_line_prob)} likely all the way)</span></div>
          <div style="font-size:0.8rem;color:var(--muted);">${l.branches.map(b =>
            `if ${esc(b.san)} ${Math.round(100 * b.prob)}%${b.kind.includes("best") ? " (Stockfish's best)" : ""}: ${esc(b.answer || "end of tree")}`).join(" &middot; ")}</div>
        </div>`).join("") +
        `<div class="hint">Friction along the line = winning chances ${esc(who)} is expected to give away over the whole line. Lines are ordered by the v2 engine's own choice, so line A's first move is the v2 friction move.</div>`;
    }

    function prepCfg() {
      return { ...v2Cfg(), our_moves: document.getElementById("prep-moves").value,
               root_lines: document.getElementById("prep-lines").value };
    }
    document.getElementById("prep-build").addEventListener("click", async () => {
      const data = await v2Post("/api/prep/build", prepCfg());
      if (data.svg) renderState(data); else showError(data.error || "Server error");
    });
    document.getElementById("prep-stop").addEventListener("click", () => v2Post("/api/prep/stop", {}));
    document.getElementById("prep-load").addEventListener("click", async () => {
      const data = await v2Post("/api/prep/load", v2Cfg());
      if (data.svg) { renderState(data); if (data.notice) document.getElementById("prep-status").textContent = data.notice; }
      else showError(data.error || "Server error");
    });
    let prepWasRunning = false;
    setInterval(async () => {
      if (busy || document.hidden) return;
      try {
        const r = await fetch("/api/prep/status");
        if (!r.ok) return;
        const d = await r.json();
        renderPrep(d.prep, d.job, d.trees);
        if (prepWasRunning && !d.job.running) getState("/api/state");   // tree finished: redraw with its arrow
        prepWasRunning = d.job.running;
      } catch (e) { /* server restarting: ignore */ }
    }, 3000);

    loadInitial();
  </script>
</body>
</html>
"""


@app.route("/")
def index() -> str:
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/profiles")
def api_profiles() -> Any:
    with SESSION.lock:
        return jsonify(
            {
                "profiles": _list_profile_files(),
                "active_profile": SESSION.profile_path,
            }
        )


@app.route("/api/state")
def api_state() -> Any:
    selected_name = request.args.get("selected")
    selected_sq = None
    if selected_name and len(selected_name) == 2:
        try:
            selected_sq = chess.parse_square(selected_name)
        except ValueError:
            selected_sq = None
    with SESSION.lock:
        return jsonify(_render_state(selected_sq=selected_sq))


@app.route("/api/settings", methods=["POST"])
def api_settings() -> Any:
    data = request.get_json(silent=True) or {}
    with SESSION.lock:
        error = None
        if "discomfort_weight" in data:
            SESSION.discomfort_weight = float(data["discomfort_weight"])
        if "max_eval_drop_cp" in data:
            SESSION.max_eval_drop_cp = min(int(data["max_eval_drop_cp"]), STRICT_MAX_CPL_LOSS)
        if "advisor_mode" in data:
            SESSION.advisor_mode = bool(data["advisor_mode"])
            if not SESSION.advisor_mode:
                SESSION.last_recommendations = None
        if "ai_enabled" in data:
            SESSION.ai_enabled = bool(data["ai_enabled"])
        if data.get("engine_version") in ("v1", "v2"):
            SESSION.engine_version = data["engine_version"]
        if "profile_path" in data and data["profile_path"]:
            try:
                SESSION.ensure_profile(str(data["profile_path"]))
            except Exception as exc:
                error = str(exc)
        if error is None and SESSION.advisor_mode and SESSION.board.turn == SESSION.human_color:
            try:
                SESSION.refresh_recommendations()
            except Exception as exc:
                error = str(exc)
        return jsonify(_render_state(error=error))


@app.route("/api/new_game", methods=["POST"])
def api_new_game() -> Any:
    data = request.get_json(silent=True) or {}
    with SESSION.lock:
        SESSION.board = chess.Board()
        SESSION.san_history = []
        SESSION.last_telemetry = None
        SESSION.last_recommendations = None
        SESSION.human_color = (
            chess.BLACK if data.get("human_color") == "black" else chess.WHITE
        )
        if "discomfort_weight" in data:
            SESSION.discomfort_weight = float(data["discomfort_weight"])
        if "max_eval_drop_cp" in data:
            SESSION.max_eval_drop_cp = min(int(data["max_eval_drop_cp"]), STRICT_MAX_CPL_LOSS)
        if "ai_enabled" in data:
            SESSION.ai_enabled = bool(data["ai_enabled"])

        error = None
        try:
            if SESSION.engine_version == "v1" or data.get("profile_path"):
                SESSION.ensure_profile(data.get("profile_path"))
            if SESSION.ai_enabled and SESSION.human_color == chess.BLACK:
                SESSION.run_engine_turn()
            if SESSION.advisor_mode:
                SESSION.refresh_recommendations()
        except Exception as exc:
            error = str(exc)

        return jsonify(_render_state(error=error))


@app.route("/api/move", methods=["POST"])
def api_move() -> Any:
    data = request.get_json(silent=True) or {}
    raw_move = str(data.get("move", "")).strip()
    with SESSION.lock:
        if "ai_enabled" in data:
            SESSION.ai_enabled = bool(data["ai_enabled"])

        if SESSION.board.is_game_over():
            return jsonify(_render_state(error="Game is already over. Click New Game."))
        if SESSION.ai_enabled and SESSION.board.turn != SESSION.human_color:
            return jsonify(_render_state(error="Wait for the engine's move."))

        move: chess.Move | None = None
        try:
            move = SESSION.board.parse_san(raw_move)
        except ValueError:
            try:
                candidate = chess.Move.from_uci(raw_move.lower())
                if candidate in SESSION.board.legal_moves:
                    move = candidate
            except ValueError:
                move = None

        if move is None:
            return jsonify(_render_state(error=f"Illegal or unrecognized move: {raw_move!r}"))

        SESSION.push_move(move)
        SESSION.last_recommendations = None
        error = None
        try:
            if SESSION.ai_enabled:
                SESSION.run_engine_turn()
            if SESSION.advisor_mode:
                SESSION.refresh_recommendations()
        except Exception as exc:
            error = str(exc)

        return jsonify(_render_state(error=error))


@app.route("/api/undo", methods=["POST"])
def api_undo() -> Any:
    with SESSION.lock:
        if not SESSION.board.move_stack:
            return jsonify(_render_state())
        # Pop engine reply + human's last move only when AI auto-play is active
        if (
            SESSION.ai_enabled
            and SESSION.board.turn == SESSION.human_color
            and len(SESSION.board.move_stack) >= 2
        ):
            SESSION.board.pop()
            SESSION.san_history.pop()
            SESSION.board.pop()
            SESSION.san_history.pop()
        else:
            SESSION.board.pop()
            SESSION.san_history.pop()
        SESSION.last_telemetry = None
        SESSION.last_recommendations = None
        error = None
        if SESSION.advisor_mode and (not SESSION.ai_enabled or SESSION.board.turn == SESSION.human_color):
            try:
                SESSION.refresh_recommendations()
            except Exception as exc:
                error = str(exc)
        return jsonify(_render_state(error=error))


@app.route("/api/recommend", methods=["POST"])
def api_recommend() -> Any:
    with SESSION.lock:
        if SESSION.board.is_game_over():
            return jsonify(_render_state(error="Game is already over. Click New Game."))
        error = None
        try:
            SESSION.refresh_recommendations()
        except Exception as exc:
            error = str(exc)
        return jsonify(_render_state(error=error))


def _apply_downloaded_profile(result: dict[str, Any]) -> dict[str, Any]:
    with SESSION.lock:
        SESSION.profile = result["profile"]
        SESSION.profile_path = result["profile_filename"]
        if SESSION.advisor_mode and not SESSION.board.is_game_over():
            try:
                SESSION.refresh_recommendations()
            except Exception:
                pass
        return _render_state()


@app.route("/api/download_opponent", methods=["POST"])
def api_download_opponent() -> Any:
    data = request.get_json(silent=True) or {}
    username = str(data.get("username", "")).strip()
    try:
        result = download_and_profile_opponent(username, output_dir=WORKSPACE_DIR)
        state = _apply_downloaded_profile(result)
        return jsonify(
            {
                **state,
                "download_summary": {
                    k: v for k, v in result.items() if k != "profile"
                },
            }
        )
    except Exception as exc:
        with SESSION.lock:
            return jsonify(_render_state(error=str(exc))), 400


@app.route("/api/download_opponent_stream")
def api_download_opponent_stream() -> Any:
    username = request.args.get("username", "").strip()
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def worker() -> None:
        try:
            result = download_and_profile_opponent(
                username,
                output_dir=WORKSPACE_DIR,
                progress_cb=lambda msg: events.put({"type": "status", "message": msg}),
            )
            state = _apply_downloaded_profile(result)
            summary = {k: v for k, v in result.items() if k != "profile"}
            events.put({"type": "done", "summary": summary, "state": state})
        except Exception as exc:
            events.put({"type": "error", "message": str(exc)})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    @stream_with_context
    def generate() -> Any:
        while True:
            item = events.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return Response(generate(), mimetype="text/event-stream")


# ----------------------------------------------------------------------------- v2 engine
def _opt_int(x: Any) -> int | None:
    try:
        return int(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _opt_float(x: Any) -> float | None:
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _apply_v2_cfg(data: dict[str, Any]) -> None:
    c = SESSION.v2_cfg
    if "pgn" in data:
        if data["pgn"] != c["pgn"]:
            c.update(game=None, ply=None, player_color=None)
        c["pgn"] = str(data["pgn"] or "")
        if c["pgn"] and not data.get("player"):
            c["player"] = v2_web.default_player(c["pgn"])
    if data.get("player"):
        c["player"] = str(data["player"]).strip()
    for k in ("opp_elo", "my_elo"):
        if k in data:
            c[k] = _opt_int(data[k])
    for k in ("opp_clock", "my_clock"):
        if k in data:
            c[k] = _opt_float(data[k])
    if "tc" in data:
        c["tc"] = str(data["tc"]).strip() or None
    if data.get("depth") in v2_web.DEPTHS:
        c["depth"] = data["depth"]


@app.route("/api/v2/games", methods=["POST"])
def api_v2_games() -> Any:
    data = request.get_json(silent=True) or {}
    with SESSION.lock:
        _apply_v2_cfg(data)
        c = SESSION.v2_cfg
        try:
            listing = SESSION.v2.game_list(c["pgn"], c["player"])
        except Exception as exc:
            return jsonify({"error": str(exc), "games": []}), 400
        if c["opp_elo"] is None:
            c["opp_elo"] = listing["median_elo"]
        return jsonify({**listing, "v2_cfg": c})


@app.route("/api/v2/position", methods=["POST"])
def api_v2_position() -> Any:
    """Jump to a position in one of the player's games: you become the side to move, the player your opponent."""
    data = request.get_json(silent=True) or {}
    with SESSION.lock:
        _apply_v2_cfg(data)
        c = SESSION.v2_cfg
        try:
            pos = SESSION.v2.position(c["pgn"], c["player"], int(data.get("game", 0)), int(data.get("ply", 0)))
        except Exception as exc:
            return jsonify(_render_state(error=str(exc))), 400
        board = chess.Board()
        san = []
        for mv in pos.board.move_stack:
            san.append(board.san(mv))
            board.push(mv)
        SESSION.board, SESSION.san_history = board, san
        SESSION.human_color = board.turn
        SESSION.ai_enabled = False
        SESSION.last_telemetry = SESSION.last_recommendations = SESSION.last_v2 = None
        c.update(opp_elo=pos.opp_elo or c["opp_elo"], my_elo=pos.my_elo, tc=pos.tc,
                 opp_clock=pos.opp_clock, my_clock=pos.my_clock,
                 player_color="white" if pos.player_color == chess.WHITE else "black",
                 game=int(data.get("game", 0)), ply=len(san))
        note = None
        if board.turn == pos.player_color and not board.is_game_over():
            note = (f"It is {c['player']}'s move here. The friction move is for the side to move, so step one "
                    f"move forward or back to get a move against {c['player']}.")
        return jsonify({**_render_state(), "notice": note})


@app.route("/api/v2/analyze", methods=["POST"])
def api_v2_analyze() -> Any:
    data = request.get_json(silent=True) or {}
    with SESSION.lock:
        _apply_v2_cfg(data)
        error = None
        try:
            SESSION.run_v2()
        except FileNotFoundError as exc:
            error = f"{exc}. Run  bash student/run_app_mac.sh  once to fetch the model and find Stockfish."
        except Exception as exc:
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"
        return jsonify(_render_state(error=error))


@app.route("/api/v2/ready")
def api_v2_ready() -> Any:
    """Cheap poll (no session lock): is the friction move for the current position already worked out?"""
    board = SESSION.board.copy()
    ready = False
    if SESSION.engine_version == "v2" and not board.is_game_over():
        ready = SESSION.v2.cached(board, **SESSION.v2_kwargs()) is not None
    return jsonify({"ready": ready, "pending": SESSION.v2.pending()})


@app.route("/api/prep/build", methods=["POST"])
def api_prep_build() -> Any:
    """Build a prep tree from the current position in the background (you are the side to move)."""
    data = request.get_json(silent=True) or {}
    with SESSION.lock:
        _apply_v2_cfg(data)
        st = TreeSettings()
        for k in ("our_moves", "root_lines", "max_decisions"):
            if data.get(k) not in (None, ""):
                setattr(st, k, int(data[k]))
        try:
            SESSION.start_prep(st)
        except Exception as exc:
            return jsonify(_render_state(error=str(exc))), 400
        return jsonify(_render_state())


@app.route("/api/prep/stop", methods=["POST"])
def api_prep_stop() -> Any:
    SESSION._prep_stop.set()
    return jsonify({"ok": True})


@app.route("/api/prep/load", methods=["POST"])
def api_prep_load() -> Any:
    data = request.get_json(silent=True) or {}
    with SESSION.lock:
        _apply_v2_cfg(data)
        try:
            n = SESSION.load_prep()
        except Exception as exc:
            return jsonify(_render_state(error=f"Could not load trees: {exc}")), 400
        note = f"Loaded {n} prep tree(s) for {SESSION.v2_cfg.get('player') or 'general'}." if n else \
            "No saved prep trees for this player yet (results/prep/<player>/)."
        return jsonify({**_render_state(), "notice": note})


@app.route("/api/prep/status")
def api_prep_status() -> Any:
    """Cheap poll (no session lock): build progress and the tree's answer for the current position."""
    board = SESSION.board.copy()
    rec = SESSION.prep_recommend(board) if SESSION.prep_trees and not board.is_game_over() else None
    return jsonify({"job": SESSION.prep_job, "prep": rec, "trees": len(SESSION.prep_trees)})


@app.errorhandler(Exception)
def _api_error(exc: Exception) -> Any:
    """Any crash comes back as JSON with the message, so the page can show it (full traceback in the Terminal)."""
    if isinstance(exc, HTTPException):
        return exc
    traceback.print_exc()
    return jsonify({"error": f"Server error: {type(exc).__name__}: {exc} (details in the Terminal)"}), 500


if __name__ == "__main__":
    try:
        app.run(host="127.0.0.1", port=5000, debug=False)
    finally:
        SESSION.v2.close()      # stop Stockfish so Ctrl+C really quits
