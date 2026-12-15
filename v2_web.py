"""The v2 friction engine (s6v2 student as the opponent model) for the web app.

app.py uses this to: list a player's games from their combined PGN, jump to any position in one of them (with
the ratings, time control and clocks that game had), and ask the v2 engine for the friction move there.

The friction move is always for the SIDE TO MOVE, and the target player is the opponent who replies.
Nothing heavy is imported until it is needed, so the app still starts without torch or Stockfish.
"""
from __future__ import annotations

import copy
import os
import sys
import threading
import time
import traceback
from collections import OrderedDict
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
# Root search depth per preset. "fast" (depth 14) is the default: it is the depth the big replay test and the risk
# calibration were run at, it is 4-5x quicker than 18, and on 20 AV959 positions it picked the same move as depth 18
# 17-19 times out of 20 (about as often as depth 18 agrees with itself on 1 vs 4 threads), none worse at depth 24.
DEPTHS = {"fast": 14, "normal": 18, "deep": 22}
DEFAULT_DEPTH = "fast"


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


def default_threads() -> int:
    """Stockfish threads (FRICTION_THREADS to change). More threads do NOT make a fixed-depth search finish sooner:
    the extra threads search wider, so it takes as long or longer (measured: depth 18, 8 candidates, 1 thread 23 s
    vs 4 threads 33 s on the same 7 positions). 4 is what the app always used; try others with v2/speed_check.py."""
    return _int(os.environ.get("FRICTION_THREADS")) or 4


def default_hash_mb() -> int:
    return _int(os.environ.get("FRICTION_HASH_MB")) or 1024


@dataclass
class _Job:
    key: tuple
    board: chess.Board
    kwargs: dict
    expand: int = 0       # > 0: the opponent is to move here; queue the positions after their top `expand` replies


class V2Analyzer:
    """Holds one Stockfish process and one loaded opponent model for the whole app session.

    Speed (the deep 8-candidate Stockfish search is most of the time, so the trick is to not wait for it):
      * Stockfish keeps its hash table and our eval caches between moves, and uses all performance cores.
      * The model file and the player's opening book are loaded once, not again for every game or rating.
      * Finished results are kept: asking for a position again is instant.
      * prefetch() analyses positions you are likely to ask for next in a background thread while you think.
        A real request always goes first: it stops the background search at once (the job is put back
        in the queue) unless the background is already working on that very position, then it just waits for it.
    Results are the same as before for the same position and settings: this only changes when work is done.
    """

    def __init__(self, folder: Path = ROOT, stockfish: str | None = None, threads: int | None = None,
                 hash_mb: int | None = None, background: bool = True):
        self.folder = folder
        self.stockfish = stockfish
        self.threads = threads or default_threads()
        self.hash_mb = hash_mb or default_hash_mb()
        self._ev = None
        self._games: dict[tuple, Any] = {}
        self._opp = None
        self._opp_key = None
        self._student = None
        self._books: dict[tuple, Any] = {}
        self.lock = threading.Lock()              # one search at a time on the Stockfish process
        self._results: OrderedDict[tuple, dict] = OrderedDict()
        self._cancel = threading.Event()
        self._cv = threading.Condition()
        self._queue: list[_Job] = []
        self._running: tuple | None = None
        self._fg_waiting = 0
        self._closed = False
        self.background = background
        self._worker: threading.Thread | None = None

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

    def _book_table(self, pgn: str, player: str):
        """The player's own moves per position, read from the PGN once (it took seconds per game switch)."""
        pg = self.games(pgn, player)
        key = (pgn, player.lower(), id(pg))
        if key not in self._books:
            from opponent_model import PersonalBook
            book = PersonalBook(None, 1.0).add_many((p.fen, p.move) for p in pg.positions() if p.mover_is_player)
            self._books = {key: book.table}
        return self._books[key]

    def _base_model(self, opp_elo: int, my_elo: int, tc: str | None):
        """The s6v2 network is loaded once; a new rating or time control only changes its inputs."""
        from student.encode import parse_tc
        from student.policy import DEFAULT_MODEL, StudentPolicy
        if self._student is None:
            self._student = StudentPolicy(DEFAULT_MODEL, opp_elo=opp_elo, my_elo=my_elo, tc=tc, device="cpu")
        st = self._student
        st.opp_elo, st.my_elo = opp_elo, my_elo
        st.base, st.inc = parse_tc(tc)
        st._cache.clear(); st._wdl.clear()
        return st

    def _opponent(self, pgn: str | None, player: str | None, opp_elo: int, my_elo: int, tc: str | None,
                  book_k: float = 4.0):
        key = (pgn, (player or "").lower(), opp_elo, my_elo, tc, book_k)
        if key != self._opp_key:
            from opponent_model import PersonalBook
            base = self._base_model(opp_elo, my_elo, tc)
            opp = base
            if pgn and player and book_k > 0:
                opp = PersonalBook(base, book_k)
                opp.table = self._book_table(pgn, player)
            self._opp, self._opp_key = opp, key
        return self._opp

    def _resolve(self, pgn, player, opp_elo, my_elo):
        if opp_elo is None and pgn and player:
            opp_elo = self.games(pgn, player).median_elo
        opp_elo = opp_elo or 1500
        return opp_elo, my_elo or opp_elo

    @staticmethod
    def _key(board: chess.Board, kw: dict) -> tuple:
        # the position plus the last 8 moves (the model reads the history) plus every input that changes the answer
        hist = tuple(m.uci() for m in board.move_stack[-8:])
        return (board.fen(), hist, kw["pgn"], (kw["player"] or "").lower(), kw["opp_elo"], kw["my_elo"], kw["tc"],
                kw["depth"], kw["opp_clock"], kw["my_clock"], kw["plies"])

    def _compute(self, board: chess.Board, kw: dict) -> dict[str, Any]:
        """Run the engine. Caller holds self.lock."""
        ev = self._evaluator()
        opp = self._opponent(kw["pgn"], kw["player"], kw["opp_elo"], kw["my_elo"], kw["tc"])
        base = getattr(opp, "base", opp)
        if hasattr(base, "set_clocks"):
            base.set_clocks(kw["opp_clock"], kw["my_clock"], None)
        settings = Settings(root_depth=DEPTHS.get(kw["depth"], 18), plies=kw["plies"])
        eng = FrictionEngine(ev, opp, settings, tc=kw["tc"])    # loads models/risk_calibration.json if present
        d = eng.choose(board)
        return summarise(d, board, opp_elo=kw["opp_elo"], my_elo=kw["my_elo"], tc=kw["tc"], player=kw["player"],
                         calibrated=eng.risk_cal is not None)

    def _store(self, key: tuple, res: dict) -> None:
        self._results[key] = res
        self._results.move_to_end(key)
        while len(self._results) > 3000:      # a prep tree is a few hundred positions
            self._results.popitem(last=False)

    def _args(self, board, pgn, player, opp_elo, my_elo, tc, depth, opp_clock, my_clock, plies):
        if board.is_game_over():
            raise ValueError("The game is over in this position.")
        opp_elo, my_elo = self._resolve(pgn, player, opp_elo, my_elo)
        return dict(pgn=pgn, player=player, opp_elo=opp_elo, my_elo=my_elo, tc=tc, depth=depth,
                    opp_clock=opp_clock, my_clock=my_clock, plies=plies)

    def cached(self, board: chess.Board, **kw) -> dict[str, Any] | None:
        """The finished result for this position and settings, if there is one (no work)."""
        try:
            key = self._key(board, self._args(board, **{**_DEFAULT_KW, **kw}))
        except Exception:
            return None
        with self._cv:
            r = self._results.get(key)
        return copy.deepcopy(r) if r is not None else None

    def analyse(self, board: chess.Board, *, pgn: str | None, player: str | None, opp_elo: int | None,
                my_elo: int | None, tc: str | None, depth: str = DEFAULT_DEPTH, opp_clock: float | None = None,
                my_clock: float | None = None, plies: int = 1) -> dict[str, Any]:
        t0 = time.time()
        kw = self._args(board, pgn, player, opp_elo, my_elo, tc, depth, opp_clock, my_clock, plies)
        key = self._key(board, kw)
        with self._cv:
            self._fg_waiting += 1
            try:
                while self._running == key:            # the background is on this very position: wait for it
                    self._cv.wait()
                hit = self._results.get(key)
                if hit is None and self._running is not None:
                    self._cancel.set()                 # a guess is running: stop it, we go first
            except BaseException:
                self._fg_waiting -= 1
                raise
        try:
            if hit is None:
                with self.lock:
                    self._cancel.clear()
                    hit = self._results.get(key)
                    if hit is None:
                        ev = self._evaluator()
                        ev.cancel = None               # the real request is never stopped
                        res = self._compute(board.copy(), kw)
                        res["seconds"] = round(time.time() - t0, 2)
                        with self._cv:
                            self._store(key, res)
                        hit, fresh = res, True
                    else:
                        fresh = False
            else:
                fresh = False
        finally:
            with self._cv:
                self._fg_waiting -= 1
                self._cv.notify_all()
        out = copy.deepcopy(hit)
        out["from_cache"] = not fresh
        out["wait_seconds"] = round(time.time() - t0, 2)
        return out

    # ------------------------------------------------------------------ background
    def prefetch(self, items: list[tuple[chess.Board, dict, int]]) -> int:
        """Analyse these positions in the background, in order, replacing anything still queued.
        items = (board, settings as analyse() takes them, expand). expand = 0: analyse this position.
        expand = n > 0: the OPPONENT is to move here; analyse the positions after the model's n likeliest replies.
        Returns how many jobs were queued (finished ones are skipped)."""
        if not self.background or self._closed:
            return 0
        jobs = []
        for b, kw, n in items:
            try:
                a = self._args(b, **{**_DEFAULT_KW, **kw})
            except Exception:
                continue
            key = self._key(b, a) + (("expand", n),) if n else self._key(b, a)
            if all(j.key != key for j in jobs):
                jobs.append(_Job(key, b.copy(), a, n))
        with self._cv:
            if self._running is not None and all(j.key != self._running for j in jobs):
                self._cancel.set()                     # the running guess is no longer wanted
            self._queue = [j for j in jobs if j.key not in self._results and j.key != self._running]
            n = len(self._queue)
            self._cv.notify_all()
            if n and self._worker is None:
                self._worker = threading.Thread(target=self._work, name="friction-prefetch", daemon=True)
                self._worker.start()
        return n

    def pending(self) -> int:
        with self._cv:
            return len(self._queue) + (self._running is not None)

    def _work(self) -> None:
        from sf_eval import Cancelled
        while True:
            with self._cv:
                while not self._closed and (not self._queue or self._fg_waiting):
                    self._cv.wait()
                if self._closed:
                    return
                job = self._queue.pop(0)
                if job.key in self._results:
                    continue
                self._running = job.key
                self._cancel.clear()
            try:
                with self.lock:
                    with self._cv:
                        go = not self._fg_waiting and not self._cancel.is_set()
                    if go and job.expand:
                        children = self._likely_children(job)
                        with self._cv:
                            have = {j.key for j in self._queue}
                            self._queue[:0] = [c for c in children if c.key not in self._results and c.key not in have]
                    elif go:
                        ev = self._evaluator()
                        ev.cancel = self._cancel
                        try:
                            res = self._compute(job.board, job.kwargs)
                            with self._cv:
                                self._store(job.key, res)
                        finally:
                            ev.cancel = None
                    else:
                        raise Cancelled()
            except Cancelled:
                with self._cv:                         # put it back unless something newer replaced the queue
                    if job.key not in self._results and self._fg_waiting and all(j.key != job.key for j in self._queue):
                        self._queue.insert(0, job)
            except Exception:
                traceback.print_exc()                  # a guess failed: the real request will show the error
            finally:
                with self._cv:
                    self._running = None
                    self._cv.notify_all()

    def _likely_children(self, job: _Job) -> list[_Job]:
        """Positions after the opponent's likeliest replies (caller holds self.lock)."""
        kw = job.kwargs
        opp = self._opponent(kw["pgn"], kw["player"], kw["opp_elo"], kw["my_elo"], kw["tc"])
        base = getattr(opp, "base", opp)
        if hasattr(base, "set_clocks"):
            base.set_clocks(kw["opp_clock"], kw["my_clock"], None)
        dist = opp.predict(job.board)
        out = []
        for m, _ in sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:job.expand]:
            b = job.board.copy(); b.push(m)
            if not b.is_game_over():
                ckw = {**kw, "opp_clock": None, "my_clock": None}   # the app forgets clocks once a move is made
                out.append(_Job(self._key(b, ckw), b, ckw))
        return out

    # ------------------------------------------------------------------ prep trees (prep/prep_tree.py)
    def reply_probs(self, board: chess.Board, **kw) -> dict:
        """The opponent model's reply probabilities here (the target player to move)."""
        a = self._args(board, **{**_DEFAULT_KW, **kw})
        with self.lock:
            opp = self._opponent(a["pgn"], a["player"], a["opp_elo"], a["my_elo"], a["tc"])
            base = getattr(opp, "base", opp)
            if hasattr(base, "set_clocks"):
                base.set_clocks(a["opp_clock"], a["my_clock"], None)
            return dict(opp.predict(board))

    def best_reply(self, board: chess.Board, depth: int = 12):
        """Stockfish's best move for the side to move (cached by the evaluator)."""
        if board.is_game_over():
            return None
        with self.lock:
            lines = self._evaluator().analyse(board, 1, depth)
        return lines[0].move if lines else None

    def seed(self, board: chess.Board, result: dict, **kw) -> None:
        """Store a finished result (e.g. from a saved prep tree) so asking for that position is instant."""
        try:
            key = self._key(board, self._args(board, **{**_DEFAULT_KW, **kw}))
        except Exception:
            return
        with self._cv:
            if key not in self._results:
                self._store(key, copy.deepcopy(result))

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._queue = []
            self._cancel.set()
            self._cv.notify_all()
        with self.lock:
            if self._ev is not None:
                self._ev.close()
                self._ev = None


_DEFAULT_KW = dict(pgn=None, player=None, opp_elo=None, my_elo=None, tc=None, depth=DEFAULT_DEPTH,
                   opp_clock=None, my_clock=None, plies=1)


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
