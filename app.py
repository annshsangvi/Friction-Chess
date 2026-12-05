"""Phase 4: Lightweight Interactive Web GUI for Friction Chess.

Single-file Flask application using python-chess's built-in SVG board
renderer, live weakness-profile loading, adjustable Discomfort Weight,
and real-time engine telemetry.
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Any

import chess
import chess.svg
from flask import Flask, Response, jsonify, render_template_string, request, stream_with_context

from advisor import recommend_moves
from download_opponent import download_and_profile_opponent
from friction_engine import STRICT_MAX_CPL_LOSS, load_weakness_profile, select_friction_move
from stockfish_wrapper import StockfishEvaluator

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

    def run_engine_turn(self) -> None:
        if self.board.is_game_over() or self.board.turn == self.human_color:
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

    svg_markup = chess.svg.board(
        board,
        orientation=SESSION.human_color,
        lastmove=last_move,
        check=check_sq,
        fill=squares_highlight,
        coordinates=False,
        size=520,
    )

    legal_moves_uci = [m.uci() for m in board.legal_moves]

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
          <div class="control-group">
            <label for="profile-select">Weakness Profile JSON</label>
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
      opponentLabel.textContent = `Target: ${state.profile_player}`;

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
        const data = await res.json();
        selectedSquare = null;
        renderState(data);
      } finally {
        busy = false;
      }
    }

    async function loadInitial() {
      const res = await fetch("/api/state");
      renderState(await res.json());
    }

    boardSvg.addEventListener("click", async (ev) => {
      if (busy || !state || state.is_game_over) return;
      if (state.ai_enabled && state.turn !== state.human_color) return;
      const sq = squareNameFromClick(ev);

      if (!selectedSquare) {
        selectedSquare = sq;
        const res = await fetch(`/api/state?selected=${encodeURIComponent(sq)}`);
        renderState(await res.json());
        return;
      }

      if (selectedSquare === sq) {
        selectedSquare = null;
        const res = await fetch("/api/state");
        renderState(await res.json());
        return;
      }

      const baseUci = selectedSquare + sq;
      const promoUci = baseUci + promoSelect.value;
      const moveStr = state.legal_moves.includes(promoUci) ? promoUci : baseUci;

      if (!state.legal_moves.includes(moveStr)) {
        selectedSquare = sq;
        const res = await fetch(`/api/state?selected=${encodeURIComponent(sq)}`);
        renderState(await res.json());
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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
