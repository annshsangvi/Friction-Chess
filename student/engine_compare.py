"""Quick test: does swapping Allie for the student change the friction engine's advice?

For each player PGN we take positions from their games where it is THEIR OPPONENT's turn (the seat the engine
advises), run the v2 friction engine twice on each, once with Allie 2.0 as the opponent model and once with the
student, and compare what it picks. Stockfish evaluations are cached and shared, so the only thing that differs
between the two runs is the opponent model.

  python -m student.engine_compare --student ~/Downloads/student_scale.pt \
      --pgn "~/Desktop/Chess Engine Expiremental/AV959_combined.pgn" --player AV959 \
      --pgn "~/Desktop/Chess Engine Expiremental/Legace1230_combined.pgn" --player Legace1230 \
      --positions 25 --out results/engine_compare.json

Reported per player and overall:
  same_pick            % of positions where both models make the engine pick the same move
  friction_lost        win-prob points of "expected opponent give-away" lost by following the student's pick,
                       scored with Allie as the judge (0 when the picks match). This is the number that matters.
  top_reply_same       % of sound candidates where both models expect the same most likely reply
  gain_rank_corr       Spearman correlation of the two models' gain scores over the sound candidates
  model_top1           each model's top-1 on the player's own real moves (is the 7-point gap the same here?)

Everything the models see is the same: move history, both ratings, time control, and the real clocks up to the
position (hypothetical moves inside the search keep the mover's previous clock). The results file holds positions
from the players' games: it is player data, keep it out of git (results/ is ignored).
"""
from __future__ import annotations

import argparse, json, random, statistics, sys, time
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from .encode import HIST, MOVES, MOVE_IDX, glob_features, orient, parse_tc, raw_board, think_features

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v2"))


def _norm(d):
    s = sum(d.values())
    return {m: v / s for m, v in d.items()} if s > 0 else d


def _temper(d, T):
    """p ** (1/T), renormalised (T from calibrate_player; 1 = unchanged)."""
    if not T or T == 1.0:
        return d
    return _norm({m: max(v, 1e-12) ** (1.0 / T) for m, v in d.items()})


class Ctx:
    """Game facts the models need beyond the board: ratings, time control, real clocks up to the root."""

    def __init__(self, w_elo, b_elo, tc, clocks):
        self.w, self.b, self.tc = w_elo, b_elo, tc
        self.base, self.inc = parse_tc(tc)
        self.clocks = clocks          # seconds after each real ply, None if unknown

    def clocks_for(self, n):
        """Clock list for n plies: real ones, then each hypothetical ply repeats the mover's previous clock."""
        c = list(self.clocks[:n])
        while len(c) < n:
            j = len(c)
            c.append(c[j - 2] if j >= 2 else self.base)
        return c


class StudentPolicy:
    def __init__(self, path, device):
        from .model import make
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = make(ck.get("preset", "s6"), **ck.get("kw", {}))
        self.net.load_state_dict(ck["model"])
        self.v2 = ck.get("preset", "s6").endswith("v2")         # recipe v2: also previous think time + source flag
        self.src = 0.0                                          # these tests use online games
        self.dev = torch.device(device)
        self.net.to(self.dev).eval()
        self.ctx, self.cache, self.calls = None, {}, 0

    def _inputs(self, board):
        replay = chess.Board()
        raws = [raw_board(replay)]
        for m in board.move_stack:
            replay.push(m)
            raws.append(raw_board(replay))
        k, white = len(board.move_stack), board.turn == chess.WHITE
        hist = np.zeros((HIST, 64), dtype=np.uint8)
        for j in range(HIST):
            if k - j >= 0:
                hist[j] = orient(raws[k - j], white)
        c = self.ctx
        clocks = c.clocks_for(k)
        g = glob_features(c.w, c.b, c.base, c.inc, clocks, k, board, white)
        gx, _ = think_features(c.base, c.inc, clocks, k)
        gx[2] = self.src
        return hist, g, gx

    def predict(self, board):
        key = tuple(m.uci() for m in board.move_stack)
        if key in self.cache:
            return self.cache[key]
        legal = list(board.legal_moves)
        if not legal:
            return {}
        self.calls += 1
        hist, g, gx = self._inputs(board)
        args = [torch.from_numpy(hist)[None].to(self.dev), torch.from_numpy(g)[None].to(self.dev)]
        if self.v2:
            args.append(torch.from_numpy(gx)[None].to(self.dev))
        with torch.no_grad():
            pol = self.net(*args)[0]
        pol = pol[0].float().cpu()
        white = board.turn == chess.WHITE
        from .encode import mirror_uci
        idx = [MOVE_IDX[m.uci() if white else mirror_uci(m.uci())] for m in legal]
        p = torch.softmax(pol[idx], 0).tolist()
        out = _temper(dict(zip(legal, p)), getattr(self, "temp", 1.0))
        self.cache[key] = out
        return out


class AlliePolicy:
    def __init__(self, repo, threads):
        try:
            from allie.lichess.api import Allie
            self.m = Allie.from_pretrained(repo, device="cpu", threads=threads)
        except ImportError:
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained(repo, trust_remote_code=True, device="cpu", threads=threads)
        self.ctx, self.cache, self.calls = None, {}, 0

    def predict(self, board):
        key = tuple(m.uci() for m in board.move_stack)
        if key in self.cache:
            return self.cache[key]
        if not any(board.legal_moves):
            return {}
        self.calls += 1
        c = self.ctx
        mv = list(key)
        d = dict(self.m.predict(mv, white_elo=c.w, black_elo=c.b, time_control=c.tc, clocks=c.clocks_for(len(mv))))
        out = _temper(_norm({m: float(d.get(m.uci(), 0.0)) for m in board.legal_moves}), getattr(self, "temp", 1.0))
        self.cache[key] = out
        return out


def _clock_of(node):
    c = node.clock()
    return None if c is None else float(c)


def load_positions(pgn_path, player, n, seed, real_moves):
    """(engine positions, player-move positions). Engine positions: the player's opponent to move, plies 10-70,
    at most one per game, games with clocks preferred. Player-move positions: the player to move (for top-1)."""
    games = []
    with open(Path(pgn_path).expanduser(), errors="replace") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            h = g.headers
            if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
                continue
            if player.lower() not in (h.get("White", "").lower(), h.get("Black", "").lower()):
                continue
            try:
                w, b = int(h["WhiteElo"]), int(h["BlackElo"])
            except (KeyError, ValueError):
                continue
            if parse_tc(h.get("TimeControl"))[0] is None:   # correspondence / unknown: neither model's setting
                continue
            nodes = list(g.mainline())
            if len(nodes) < 14:
                continue
            color = chess.WHITE if h["White"].lower() == player.lower() else chess.BLACK
            games.append(dict(moves=[nd.move for nd in nodes], clocks=[_clock_of(nd) for nd in nodes],
                              w=w, b=b, tc=h.get("TimeControl"), color=color, id=h.get("Site", "")))
    rng = random.Random(seed)
    clocked = [g for g in games if all(c is not None for c in g["clocks"][:10])]
    pool = clocked if len(clocked) >= n else games
    rng.shuffle(pool)
    eng, own = [], []
    for g in pool:
        plies = [k for k in range(10, min(70, len(g["moves"]))) if (k % 2 == 0) == (g["color"] == chess.BLACK)]
        if not plies:
            continue
        if len(eng) < n:
            eng.append((g, rng.choice(plies)))
    for g in games:
        for k in range(10, min(80, len(g["moves"]))):
            if (k % 2 == 0) == (g["color"] == chess.WHITE):
                own.append((g, k))
    rng.shuffle(own)
    return eng, own[:real_moves], games


def board_at(g, k):
    b = chess.Board()
    for m in g["moves"][:k]:
        b.push(m)
    return b


def ctx_of(g, offset=0):
    """offset: rating offset from calibrate_player, added to both players (e.g. Chess.com -> the model's scale)."""
    return Ctx(g["w"] + offset, g["b"] + offset, g["tc"], g["clocks"])


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def compare_position(engine_cls, ev, settings, models, g, k):
    board = board_at(g, k)
    out = {}
    for name, mdl in models.items():
        mdl.ctx = ctx_of(g, getattr(mdl, "offset", 0))
        out[name] = engine_cls(ev, mdl, settings).choose(board.copy())
    da, ds = out["allie"], out["student"]
    ca = {c.uci: c for c in da.candidates if c.sound}
    cs = {c.uci: c for c in ds.candidates if c.sound}
    common = [u for u in ca if u in cs]
    lost = ca[da.move.uci()].score - ca[ds.move.uci()].score if ds.move.uci() in ca else None
    top_same = [ca[u].replies[0].san == cs[u].replies[0].san for u in common if ca[u].replies and cs[u].replies]
    return dict(
        game=g["id"], ply=k, fen=board.fen(), stockfish_best=da.best_san,
        allie_pick=da.san, student_pick=ds.san, same_pick=da.move == ds.move,
        allie_pick_gain=ca[da.move.uci()].gain, student_pick_gain_by_allie=ca.get(ds.move.uci()).gain if ds.move.uci() in ca else None,
        friction_lost=lost, n_sound=len(common),
        allie_is_stockfish_best=da.san == da.best_san, student_is_stockfish_best=ds.san == ds.best_san,
        top_reply_same=top_same, gain_rank_corr=spearman([ca[u].gain for u in common], [cs[u].gain for u in common]),
        allie_candidates={u: dict(gain=c.gain, replies=[(r.san, r.prob) for r in c.replies[:3]]) for u, c in ca.items()},
        student_candidates={u: dict(gain=c.gain, replies=[(r.san, r.prob) for r in c.replies[:3]]) for u, c in cs.items()},
    )


def top1_on_real(models, own):
    hit = {n: 0 for n in models}
    agree = 0
    nll = {n: 0.0 for n in models}
    for g, k in own:
        b = board_at(g, k)
        real = g["moves"][k]
        picks = {}
        for n, m in models.items():
            m.ctx = ctx_of(g, getattr(m, "offset", 0))
            d = m.predict(b)
            picks[n] = max(d, key=d.get)
            hit[n] += picks[n] == real
            nll[n] += -np.log(max(d.get(real, 0.0), 1e-9))
        agree += picks["allie"] == picks["student"]
    n = max(len(own), 1)
    return {**{f"{m}_top1": round(100 * hit[m] / n, 2) for m in models},
            **{f"{m}_logloss": round(nll[m] / n, 4) for m in models},
            "agreement": round(100 * agree / n, 2), "n": len(own)}


def bootstrap_ci(rows, stat, n=2000, seed=0):
    """95% interval of stat(rows) over positions resampled with replacement."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        v = stat([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        if v is not None:
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)] if vals else None


def _same(rs):
    return 100 * sum(r["same_pick"] for r in rs) / len(rs)


def _lost(rs):
    x = [r["friction_lost"] for r in rs if r["friction_lost"] is not None]
    return 100 * statistics.mean(x) if x else None


def _kept(rs):
    """% of Allie's expected friction that the student's picks keep (Allie judging)."""
    g = [r["allie_pick_gain"] for r in rs]
    x = [r["friction_lost"] or 0.0 for r in rs]
    return 100 * (1 - sum(x) / sum(g)) if sum(g) > 0 else None


def summarise(rows):
    if not rows:
        return {}
    lost = [r["friction_lost"] for r in rows if r["friction_lost"] is not None]
    tops = [x for r in rows for x in r["top_reply_same"]]
    corr = [r["gain_rank_corr"] for r in rows if r["gain_rank_corr"] is not None]
    changed = [r for r in rows if not r["same_pick"]]
    return {
        "positions": len(rows),
        "same_pick_pct": round(100 * sum(r["same_pick"] for r in rows) / len(rows), 1),
        "friction_lost_mean_wp_pct": round(100 * statistics.mean(lost), 2) if lost else None,
        "friction_lost_when_picks_differ_wp_pct": round(100 * statistics.mean([r["friction_lost"] for r in changed if r["friction_lost"] is not None]), 2) if changed else 0.0,
        "allie_pick_gain_mean_wp_pct": round(100 * statistics.mean(r["allie_pick_gain"] for r in rows), 2),
        "positions_lost_over_1pct": sum(1 for x in lost if x > 0.01),
        "top_reply_same_pct": round(100 * sum(tops) / len(tops), 1) if tops else None,
        "gain_rank_corr_median": round(statistics.median(corr), 2) if corr else None,
        "allie_pick_is_stockfish_best_pct": round(100 * sum(r["allie_is_stockfish_best"] for r in rows) / len(rows), 1),
        "student_pick_is_stockfish_best_pct": round(100 * sum(r["student_is_stockfish_best"] for r in rows) / len(rows), 1),
        "friction_kept_pct": round(_kept(rows), 1) if _kept(rows) is not None else None,
        "ci95_same_pick_pct": bootstrap_ci(rows, _same),
        "ci95_friction_lost_wp_pct": bootstrap_ci(rows, _lost),
        "ci95_friction_kept_pct": bootstrap_ci(rows, _kept),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True, help="student model file (e.g. models/student_big_s6v2.pt)")
    ap.add_argument("--pgn", action="append", required=True)
    ap.add_argument("--player", action="append", required=True)
    ap.add_argument("--positions", type=int, default=25, help="engine positions per player")
    ap.add_argument("--real-moves", type=int, default=300, help="player moves per player for the top-1 check")
    ap.add_argument("--allie-repo", default="yimingzhang/allie-2.0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--engine", help="Stockfish path")
    ap.add_argument("--root-depth", type=int, default=16)
    ap.add_argument("--reply-depth", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib", type=Path, help="calibrate_player output: per-player rating offset and temperature")
    ap.add_argument("--out", type=Path, default=Path("results/engine_compare.json"))
    a = ap.parse_args(argv)
    if len(a.pgn) != len(a.player):
        ap.error("give one --player per --pgn")

    from friction_v2 import FrictionEngine, Settings
    from sf_eval import Evaluator

    t0 = time.time()
    models = {"allie": AlliePolicy(a.allie_repo, a.threads), "student": StudentPolicy(a.student, a.device)}
    print(f"models loaded in {time.time() - t0:.0f}s", flush=True)
    settings = Settings(root_depth=a.root_depth, reply_depth=a.reply_depth)
    report = {"settings": vars(settings), "players": {}}
    calib = json.loads(a.calib.read_text()) if a.calib else {}
    all_rows = []
    with Evaluator(a.engine, a.threads, 512) as ev:
        for pgn, player in zip(a.pgn, a.player):
            eng_pos, own, games = load_positions(pgn, player, a.positions, a.seed, a.real_moves)
            for n, m in models.items():
                c = calib.get(player, {}).get("models", {}).get(n, {})
                m.offset, m.temp, m.cache = c.get("offset", 0), c.get("temperature", 1.0), {}
                if a.calib:
                    print(f"  {n}: rating offset {m.offset:+d}, temperature {m.temp}" + ("" if c else " (no calibration found)"))
            elos = [g["w"] if g["color"] == chess.WHITE else g["b"] for g in games]
            print(f"\n== {player}: {len(games)} games, median rating {int(statistics.median(elos))}, "
                  f"{len(eng_pos)} engine positions, {len(own)} own moves", flush=True)
            rows = []
            for i, (g, k) in enumerate(eng_pos):
                r = compare_position(FrictionEngine, ev, settings, models, g, k)
                rows.append(r)
                print(f"  {i + 1}/{len(eng_pos)} ply {k}: SF {r['stockfish_best']:<7} Allie {r['allie_pick']:<7} "
                      f"student {r['student_pick']:<7} lost {100 * (r['friction_lost'] or 0):.2f}  ({time.time() - t0:.0f}s)", flush=True)
            t1 = top1_on_real(models, own)
            s = summarise(rows)
            report["players"][player] = {"median_rating": int(statistics.median(elos)), "engine": s, "real_moves": t1, "rows": rows,
                                         "calibration": {n: [m.offset, m.temp] for n, m in models.items()}}
            print("  engine:", json.dumps(s), "\n  player's own moves:", json.dumps(t1), flush=True)
            all_rows += rows
    report["overall"] = summarise(all_rows)
    report["model_calls"] = {n: m.calls for n, m in models.items()}
    report["seconds"] = round(time.time() - t0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=str))
    print("\n== OVERALL ==\n" + json.dumps(report["overall"], indent=1))
    print("per player:")
    for p, v in report["players"].items():
        e = v["engine"]
        print(f"  {p} (rating {v['median_rating']}): same pick {e.get('same_pick_pct')}% {e.get('ci95_same_pick_pct')}, friction lost "
              f"{e.get('friction_lost_mean_wp_pct')} wp-pts {e.get('ci95_friction_lost_wp_pct')}, kept {e.get('friction_kept_pct')}% "
              f"{e.get('ci95_friction_kept_pct')}, own-move top-1 Allie {v['real_moves']['allie_top1']} vs student {v['real_moves']['student_top1']}")
    print(f"saved {a.out} (player data: do not commit)")


if __name__ == "__main__":
    main()
