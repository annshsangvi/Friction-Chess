"""The v2 friction engine (s6v2 student as the opponent model) for the web app.

app.py uses this to: list a player's games from their combined PGN, jump to any position in one of them (with
the ratings, time control and clocks that game had), and ask the v2 engine for the friction move there.

The friction move is always for the SIDE TO MOVE, and the target player is the opponent who replies.
Nothing heavy is imported until it is needed, so the app still starts without torch or Stockfish.
"""
from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent
V2_DIR = ROOT / "v2"
for p in (str(V2_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from friction_v2 import FrictionEngine, Settings      # noqa: E402  (light: chess + stdlib only)
from pgn_data import load_player_games                  # noqa: E402

# Bands on the RAW model forecast (chance the reply gives away 15%+ win prob), as in student/friction_tests.py.
# On held-out top-player games the real mistake rates in these bands were about 0.4% / 2.6% / 11.7%.
# The percentage shown is the calibrated chance (v2/risk_calibration.py) when models/risk_calibration.json exists.
RISK_BANDS = ((0.05, "low"), (0.15, "medium"), (1.01, "high"))
DEPTHS = {"fast": 14, "normal": 18, "deep": 22}


def risk_band(blunder_prob: float) -> str:
    for hi, name in RISK_BANDS:
        if blunder_prob < hi:
            return name
    return "high"


def list_pgns(folder: Path = ROOT) -> list[str]:
    return sorted(p.name for p in folder.glob("*.pgn"))


def default_player(pgn_name: str) -> str:
    """AV959_combined.pgn -> AV959."""
    stem = Path(pgn_name).stem
    return stem[: -len("_combined")] if stem.endswith("_combined") else stem


def _int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _tc(header: str | None) -> str | None:
    """'180+2' or '600' -> '180+2' / '600+0'; daily ('1/86400') and unknown ('-') -> None."""
    if not header or "/" in header or header == "-":
        return None
    base, _, inc = header.partition("+")
    if _int(base) is None:
        return None
    return f"{_int(base)}+{_int(inc) or 0}"


@dataclass
class Position:
    board: chess.Board
    player_color: chess.Color
    opp_elo: int | None      # the target player's rating in that game
    my_elo: int | None       # the other side's rating
    tc: str | None
    opp_clock: float | None  # target player's clock at this position, seconds
    my_clock: float | None   # side to move's clock (when it is not the player's turn)


class V2Analyzer:
    """Holds one Stockfish process and one loaded opponent model; rebuilds the model only when its inputs change."""

    def __init__(self, folder: Path = ROOT, stockfish: str | None = None, threads: int = 4, hash_mb: int = 256):
        self.folder = folder
        self.stockfish, self.threads, self.hash_mb = stockfish, threads, hash_mb
        self._ev = None
        self._games: dict[tuple, Any] = {}
        self._opp = None
        self._opp_key = None
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ games
    def _path(self, pgn: str) -> Path:
        p = (self.folder / pgn).resolve()
        if p.parent != self.folder.resolve() or p.suffix != ".pgn" or not p.is_file():
            raise FileNotFoundError(f"PGN not found in the app folder: {pgn}")
        return p

    def games(self, pgn: str, player: str):
        p = self._path(pgn)
        key = (str(p), player.lower(), p.stat().st_mtime)
        if key not in self._games:
            pg = load_player_games(p, player)
            if not pg.games:
                raise ValueError(f"No games of '{player}' in {pgn}: check the username")
            self._games = {key: pg}       # keep one player in memory
        return self._games[key]

    def game_list(self, pgn: str, player: str, limit: int = 300) -> dict[str, Any]:
        pg = self.games(pgn, player)
        rows = []
        for i in range(len(pg.games) - 1, max(-1, len(pg.games) - 1 - limit), -1):   # newest first
            g, c = pg.games[i], pg.colors[i]
            h = g.headers
            plies = sum(1 for _ in g.mainline_moves())
            rows.append({"idx": i, "date": h.get("UTCDate") or h.get("Date", "?"),
                         "color": "white" if c == chess.WHITE else "black",
                         "opponent": h.get("Black") if c == chess.WHITE else h.get("White"),
                         "result": h.get("Result", "*"), "tc": h.get("TimeControl", "?"), "plies": plies})
        return {"player": pg.player, "count": len(pg.games), "median_elo": pg.median_elo, "games": rows}

    def position(self, pgn: str, player: str, idx: int, ply: int) -> Position:
        pg = self.games(pgn, player)
        if not 0 <= idx < len(pg.games):
            raise IndexError("no such game")
        g, color = pg.games[idx], pg.colors[idx]
        board = g.board()
        clocks: dict[chess.Color, float] = {}
        node = g
        for _ in range(max(0, ply)):
            if not node.variations:
                break
            node = node.variations[0]
            mover = board.turn
            board.push(node.move)
            clk = node.clock()
            if clk is not None:
                clocks[mover] = clk
        h = g.headers
        welo, belo = _int(h.get("WhiteElo")), _int(h.get("BlackElo"))
        pe, oe = (welo, belo) if color == chess.WHITE else (belo, welo)
        return Position(board, color, pe, oe, _tc(h.get("TimeControl")), clocks.get(color), clocks.get(not color))

    # ------------------------------------------------------------------ engine
    def _evaluator(self):
        if self._ev is None:
            from sf_eval import Evaluator
            self._ev = Evaluator(self.stockfish, self.threads, self.hash_mb)
        return self._ev

    def _opponent(self, pgn: str | None, player: str | None, opp_elo: int, my_elo: int, tc: str | None,
                  book_k: float = 4.0):
        key = (pgn, (player or "").lower(), opp_elo, my_elo, tc, book_k)
        if key != self._opp_key:
            from opponent_model import PersonalBook
            from student.policy import DEFAULT_MODEL, StudentPolicy
            base = StudentPolicy(DEFAULT_MODEL, opp_elo=opp_elo, my_elo=my_elo, tc=tc, device="cpu")
            opp = base
            if pgn and player and book_k > 0:
                pg = self.games(pgn, player)
                rows = [(p.fen, p.move) for p in pg.positions() if p.mover_is_player]
                opp = PersonalBook(base, book_k).add_many(rows)
            self._opp, self._opp_key = opp, key
        return self._opp

    def analyse(self, board: chess.Board, *, pgn: str | None, player: str | None, opp_elo: int | None,
                my_elo: int | None, tc: str | None, depth: str = "normal", opp_clock: float | None = None,
                my_clock: float | None = None, plies: int = 1) -> dict[str, Any]:
        if board.is_game_over():
            raise ValueError("The game is over in this position.")
        if opp_elo is None and pgn and player:
            opp_elo = self.games(pgn, player).median_elo
        opp_elo = opp_elo or 1500
        my_elo = my_elo or opp_elo
        with self.lock:
            ev = self._evaluator()
            opp = self._opponent(pgn, player, opp_elo, my_elo, tc)
            base = getattr(opp, "base", opp)
            if hasattr(base, "set_clocks"):
                base.set_clocks(opp_clock, my_clock, None)
            settings = Settings(root_depth=DEPTHS.get(depth, 18), plies=plies)
            eng = FrictionEngine(ev, opp, settings, tc=tc)    # loads models/risk_calibration.json if present
            d = eng.choose(board)
        return summarise(d, board, opp_elo=opp_elo, my_elo=my_elo, tc=tc, player=player,
                         calibrated=eng.risk_cal is not None)

    def close(self) -> None:
        if self._ev is not None:
            self._ev.close()
            self._ev = None


def summarise(d, board: chess.Board, **context) -> dict[str, Any]:
    """Decision -> what the UI shows: the move, its risk for the opponent, its cost vs Stockfish, the candidates."""
    out = d.to_dict()
    chosen = next(c for c in d.candidates if c.uci == d.move.uci())
    best = d.candidates[0]
    out.update({
        "fen": board.fen(),
        "side": "white" if board.turn == chess.WHITE else "black",
        "risk": risk_band(chosen.blunder_prob),
        "blunder_prob": chosen.blunder_prob,
        "risk_prob": _shown(chosen),
        "gain": chosen.gain,
        "cost_wp": chosen.wp_loss,
        "cost_cp": chosen.cp_loss,
        "eval_cp": chosen.cp,
        "same_as_best": d.move.uci() == best.uci,
        "best_risk_prob": _shown(best),
        "context": context,
    })
    for c, cand in zip(out["candidates"], d.candidates):
        c["risk_band"] = risk_band(cand.blunder_prob) if cand.sound else None
        c["risk_prob"] = _shown(cand) if cand.sound else None
    return out


def _shown(c) -> float:
    """Calibrated chance when the engine had a calibration, else the raw model forecast."""
    r = getattr(c, "risk", None)
    return c.blunder_prob if r is None else r
