"""Two free tests of the friction engine (s6v2 as its opponent model), no live opponent needed.

  replay  Each player's recent real games. At positions where the player's OPPONENT was to move (the seat the engine
          advises), the engine names its friction move and Stockfish names its best move. We then look at what the
          opponent really played, and how well the player answered:
            - after a move that matched the friction pick (and was not Stockfish's), vs
            - after a move that matched Stockfish's pick (and was not the friction pick).
          Plus a check of the engine's forecasts: when it says "this reply is risky for them", do they really err more?
  match   Stand-in games: the friction engine plays against a bot that imitates the player (Allie 2.0 at the player's
          rating and time control: a different model from the engine's own s6v2, so the engine cannot just read its
          own mind), and plain Stockfish plays the same bot from the same openings. Same bot dice in both games.

  python -m student.friction_tests replay --pgn FILE --player NAME [--pgn ... --player ...] --since 2026-10-01
  python -m student.friction_tests match  --pgn FILE --player NAME --openings 20
Both write results/<test>/report.html (open it in a browser: every move with its accuracy and mistake level) and
results/<test>/report.md, and print a short summary. They are resumable: finished positions / games are kept.
Player games and results stay in results/ (git-ignored).
"""
from __future__ import annotations

import argparse, hashlib, html, itertools, json, math, random, statistics, sys, time
from datetime import date
from pathlib import Path

import chess
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "v2"))
sys.path.insert(0, str(ROOT / "v4"))

from .encode import parse_tc  # noqa: E402

# ---------------------------------------------------------------- move quality, in plain words
# Win chance = Stockfish's evaluation turned into "chance to win" for the player who moved (0-100%), the curve Lichess
# uses. A move's cost = how much win chance it gave away compared with the best move.
LEVELS = [(20, "Blunder"), (10, "Mistake"), (5, "Inaccuracy"), (0, "Good")]


def level(lost_pct):
    for t, name in LEVELS:
        if lost_pct >= t:
            return name
    return "Good"


def accuracy(lost_pct):
    """Lichess-style move accuracy 0-100 from win chance lost (0 lost = 100)."""
    return max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * lost_pct) - 3.1669))


def win_pct(cp):
    from sf_eval import win_prob
    return 100.0 * win_prob(cp)


def judge_move(ev, board, move, depth):
    """Win chance (mover's view) before and after `move`, and what it cost. Best = Stockfish's best at `depth`."""
    before = win_pct(ev.value(board, depth))
    b = board.copy(); b.push(move)
    after = 100.0 - win_pct(ev.value(b, depth))
    lost = max(0.0, before - after)
    return dict(before=round(before, 1), after=round(after, 1), lost=round(lost, 1), level=level(lost),
                accuracy=round(accuracy(lost), 1))


# ---------------------------------------------------------------- statistics
def boot_ci(groups, stat, n=2000, seed=0):
    """95% interval by resampling whole games (positions from one game are not independent)."""
    keys = list(groups)
    if len(keys) < 3:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        rows = [r for i in pick for r in groups[keys[i]]]
        v = stat(rows)
        if v is not None:
            vals.append(v)
    if len(vals) < 50:
        return None
    return [round(float(np.percentile(vals, 2.5)), 1), round(float(np.percentile(vals, 97.5)), 1)]


def rate(rows, key="mistake"):
    return 100.0 * sum(r[key] for r in rows) / len(rows) if rows else None


# ---------------------------------------------------------------- games
def load_games(pgn, player, since=None, until=None):
    out = []
    with open(Path(pgn).expanduser(), errors="replace") as f:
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
            if parse_tc(h.get("TimeControl"))[0] is None:
                continue
            d = (h.get("UTCDate") or h.get("Date") or "").replace(".", "-")
            if since and d < since or until and d >= until:
                continue
            nodes = list(g.mainline())
            if len(nodes) < 20:
                continue
            color = chess.WHITE if h["White"].lower() == player.lower() else chess.BLACK
            clk = [nd.clock() for nd in nodes]
            out.append(dict(moves=[nd.move for nd in nodes], clocks=[None if c is None else float(c) for c in clk],
                            w=w, b=b, tc=h.get("TimeControl"), color=color, date=d,
                            id=h.get("Link") or h.get("Site") or f"{d} {h.get('White')}-{h.get('Black')}",
                            opp=h["Black"] if color == chess.WHITE else h["White"]))
    return out


_POL = {}


def get_policy(path, opp_elo, my_elo, tc):
    """One loaded model, re-pointed at each game (loading it per position would be slow)."""
    from .policy import StudentPolicy
    if path not in _POL:
        _POL[path] = StudentPolicy(path, device="cpu")
    pol = _POL[path]
    pol.opp_elo, pol.my_elo = opp_elo, my_elo
    pol.base, pol.inc = parse_tc(tc)
    pol._cache.clear(); pol._wdl.clear()
    return pol


def student_for(path, g, k, offset):
    """The engine's opponent model set up for the position before ply k (our seat to move, the player next)."""
    pl = g["w"] if g["color"] == chess.WHITE else g["b"]
    me = g["b"] if g["color"] == chess.WHITE else g["w"]
    base, inc = parse_tc(g["tc"])
    pol = get_policy(path, pl + offset, me + offset, g["tc"])
    c = lambda j: (base if j < 0 else g["clocks"][j]) if j < len(g["clocks"]) else None
    opp_c, my_c, prev = c(k - 1), c(k - 2), None
    if k >= 3 and c(k - 3) is not None and c(k - 1) is not None:
        prev = max(0.0, c(k - 3) - c(k - 1) + (inc or 0))
    pol.set_clocks(opp_clock=opp_c, my_clock=my_c, opp_last_think=prev)
    return pol


# ---------------------------------------------------------------- which friction engine
def versions(a):
    return [v.strip() for v in str(getattr(a, "engine_version", "v2")).split(",") if v.strip()]


def make_engine(a, version=None):
    """(engine class, settings): v2 looks one opponent reply ahead, v4 searches lines two opponent decisions deep."""
    if (version or versions(a)[0]) == "tree":
        sys.path.insert(0, str(ROOT))
        from prep.tree_rank import SettingsTree, TreeRankEngine
        return TreeRankEngine, SettingsTree(root_depth=a.root_depth, reply_depth=a.reply_depth,
                                            inner_depth=a.inner_depth, tree_moves=a.tree_moves,
                                            tree_lines=a.tree_lines, tree_replies=a.tree_replies,
                                            tree_min_reach=a.tree_min_reach)
    if (version or versions(a)[0]) == "v4":
        from friction_v4 import LineSearchEngine, SettingsV4
        return LineSearchEngine, SettingsV4(root_depth=a.root_depth, reply_depth=a.reply_depth,
                                            inner_depth=a.inner_depth)
    from friction_v2 import FrictionEngine, Settings
    return FrictionEngine, Settings(root_depth=a.root_depth, reply_depth=a.reply_depth)


# ---------------------------------------------------------------- test 1: replay
def read_rows(path):
    """Saved rows; a line cut off by Ctrl+C is dropped and rewritten clean, so that position is simply redone."""
    rows, good = [], []
    for l in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(l)); good.append(l)
        except json.JSONDecodeError:
            pass
    if len(good) != len(Path(path).read_text().splitlines()):
        Path(path).write_text("".join(x + "\n" for x in good))
    return rows


def replay_dir(a, v):
    """One folder per engine version; a single-version run keeps the old name 'replay'."""
    return Path(a.out) / ("replay" if len(versions(a)) == 1 else f"replay_{v}")


def worth_testing(ev, board, real, depth):
    """Cheap Stockfish check that skips positions which can never land in a compared group:
    the real move was clearly unsound (more than 150 cp worse than best), or only one move was sound
    (then the friction pick must be Stockfish's best). Loose limits, so nothing comparable is lost."""
    lines = ev.analyse(board, 4, depth)
    if len(lines) < 2:
        return False
    best = lines[0].cp
    by = {l.move: l.cp for l in lines}
    if real in by:
        real_cp = by[real]
    else:
        b = board.copy(); b.push(real)
        real_cp = -ev.value(b, max(1, depth - 1))
    return best - real_cp <= 150 and best - lines[1].cp <= 100


def run_replay(a):
    from sf_eval import Evaluator
    vs = versions(a)
    files, done = {}, {v: {} for v in vs}
    for v in vs:
        d = replay_dir(a, v); d.mkdir(parents=True, exist_ok=True)
        (d / "engine.txt").write_text(v)
        files[v] = d / "positions.jsonl"
        if files[v].exists():
            for r in read_rows(files[v]):
                done[v][(r["player"], r["game"], r["ply"])] = r
    skip_file = Path(a.out) / "skipped_positions.txt"           # positions the cheap check ruled out (kept for resume)
    skipped = set(skip_file.read_text().splitlines()) if skip_file.exists() else set()
    engines = {v: make_engine(a, v) for v in vs}
    t0 = time.time()
    with Evaluator(a.engine, a.threads, 512) as ev, open(skip_file, "a") as fskip:
        fouts = {v: open(files[v], "a") for v in vs}
        per = []
        for pgn, player in zip(a.pgn, a.player):
            games = load_games(pgn, player, a.since or None)
            print(f"== {player}: {len(games)} games since {a.since or 'the start'}", flush=True)
            rng = random.Random(a.seed)
            cand = [(player, g, k) for g in games for k in range(a.min_ply, min(a.max_ply, len(g["moves"]) - 1))
                    if (k % 2 == 0) == (g["color"] == chess.BLACK)]
            rng.shuffle(cand)
            per.append(cand[: a.positions])
        # take turns between players, so a run stopped early still covers everyone evenly
        cand = [x for tup in itertools.zip_longest(*per) for x in tup if x is not None]
        if True:
            for i, (player, g, k) in enumerate(cand):
                if a.max_hours and time.time() - t0 > a.max_hours * 3600:
                    print(f"\nStopped after {a.max_hours} hours (progress is saved; run the same command again to continue).")
                    break
                key = (player, g["id"], k)
                skey = f"{player}|{g['id']}|{k}"
                todo = [v for v in vs if key not in done[v]]
                if not todo or skey in skipped:
                    continue
                board = chess.Board()
                for m in g["moves"][:k]:
                    board.push(m)
                real = g["moves"][k]
                if a.filter_depth and not worth_testing(ev, board, real, a.filter_depth):
                    skipped.add(skey); fskip.write(skey + "\n"); fskip.flush()
                    continue
                after = board.copy(); after.push(real)
                reply = g["moves"][k + 1]
                q = judge_move(ev, after, reply, a.judge_depth)
                ours = judge_move(ev, board, real, a.judge_depth)
                for v in todo:
                  Engine, settings = engines[v]
                  pol = student_for(a.student, g, k, a.offset)
                  eng = Engine(ev, pol, settings, tc=g["tc"]) if v in ("v2", "tree") else Engine(ev, pol, settings)
                  if v == "tree":
                      eng.only_if_sound = real     # the tree pick can only change a group when the real move is sound
                  d = eng.choose(board)
                  cands = {c.uci: c for c in d.candidates}
                  rc = cands.get(real.uci())
                  r = dict(player=player, game=g["id"], date=g["date"], ply=k, tc=g["tc"], move_no=k // 2 + 1,
                         side="White" if board.turn == chess.WHITE else "Black",
                         real=board.san(real), friction=d.san, stockfish=d.best_san,
                         real_quality=ours, player_reply=after.san(reply), reply=q,
                         mistake=q["lost"] >= 10, blunder=q["lost"] >= 20,
                         group=("friction" if real == d.move and d.san != d.best_san else
                                "stockfish" if d.san != d.best_san and board.san(real) == d.best_san else
                                "same" if d.san == d.best_san and real == d.move else "other"),
                         # forecast: calibrated when models/risk_calibration.json exists (v2), else raw
                         forecast=None if rc is None else round(100 * (rc.blunder_prob if getattr(rc, "risk", None)
                                                                       is None else rc.risk), 1),
                         forecast_raw=None if rc is None else round(100 * rc.blunder_prob, 1),
                         forecast_gain=None if rc is None else round(100 * rc.gain, 1),
                         real_sound=None if rc is None else rc.sound, engine=v)
                  fouts[v].write(json.dumps(r) + "\n"); fouts[v].flush()
                  done[v][key] = r
                  print(f"  {i + 1}/{len(cand)} {v} move {r['move_no']}: played {r['real']:<7} friction {r['friction']:<7} "
                        f"Stockfish {r['stockfish']:<7} -> {player} answered {r['player_reply']:<7} {q['level']:<10} "
                        f"(lost {q['lost']:.0f}% win chance)  [{time.time() - t0:.0f}s]", flush=True)
        for f in fouts.values():
            f.close()
    for v in vs:
        write_replay_report([r for r in done[v].values() if r["player"] in a.player], replay_dir(a, v))
    if len(vs) > 1:
        write_compare_report({v: [r for r in done[v].values() if r["player"] in a.player] for v in vs},
                             Path(a.out) / "replay_compare")


_TC = {}


def speed_of(r):
    """bullet (< 3 min), blitz (< 10 min), else rapid or slower; from the row, or looked up in results/strong/."""
    tc = r.get("tc")
    if tc is None:
        key = r["player"]
        if key not in _TC:
            f = ROOT / "results" / "strong" / f"{key}_chesscom.pgn"
            _TC[key] = {g["id"]: g["tc"] for g in load_games(f, key)} if f.exists() else {}
        tc = _TC[key].get(r["game"])
    base, inc = parse_tc(tc)
    if base is None:
        return None
    t = base + 40 * (inc or 0)
    return "bullet" if t < 180 else "blitz" if t < 600 else "rapid or slower"


def replay_summary(rows):
    by_game = lambda rs: {g: [r for r in rs if r["game"] == g] for g in {r["game"] for r in rs}}
    s = {}
    for grp in ("friction", "stockfish"):
        rs = [r for r in rows if r["group"] == grp]
        s[grp] = dict(n=len(rs), mistake=rate(rs), blunder=rate(rs, "blunder"),
                      avg_lost=round(statistics.mean(r["reply"]["lost"] for r in rs), 1) if rs else None,
                      ci=boot_ci(by_game(rs), rate))
    both = [r for r in rows if r["group"] in ("friction", "stockfish")]

    def diff(rs):
        f = [r for r in rs if r["group"] == "friction"]; st = [r for r in rs if r["group"] == "stockfish"]
        return rate(f) - rate(st) if f and st else None
    s["difference"] = dict(value=None if not (s["friction"]["n"] and s["stockfish"]["n"]) else
                           round(s["friction"]["mistake"] - s["stockfish"]["mistake"], 1), ci=boot_ci(by_game(both), diff))
    s["matched"] = dict(value=matched_diff(both), ci=boot_ci(by_game(both), matched_diff))
    s["needed"] = needed_per_group(both)
    fc = [r for r in rows if r["forecast"] is not None]
    bands = []
    for lo, hi, name in ((0, 5, "low (under 5%)"), (5, 15, "medium (5-15%)"), (15, 101, "high (15% or more)")):
        rs = [r for r in fc if lo <= r["forecast"] < hi]
        for r in rs:
            r["big_error"] = r["reply"]["lost"] >= 15            # same threshold as the engine's forecast
        bands.append(dict(band=name, n=len(rs), forecast=round(statistics.mean(r["forecast"] for r in rs), 1) if rs else None,
                          real=round(rate(rs, "big_error"), 1) if rs else None,
                          ci=boot_ci(by_game(rs), lambda x: rate(x, "big_error"))))
    s["forecast_bands"] = bands
    return s


def stratum(r):
    """Like-for-like bucket: game speed, stage of the game and how good the position was for the mover."""
    wp = (r.get("real_quality") or {}).get("before", 50)
    return (speed_of(r), "opening" if r["ply"] < 30 else "middlegame" if r["ply"] < 60 else "late",
            "losing" if wp < 35 else "winning" if wp > 65 else "balanced")


def matched_diff(rows):
    """Friction minus Stockfish mistake rate, compared only inside buckets of similar positions, then averaged
    (buckets with both kinds weigh by how many positions they hold). Removes differences that only come from
    friction-style moves being played in other kinds of positions (faster games, later, worse evals...)."""
    cells = {}
    for r in rows:
        cells.setdefault(stratum(r), {"friction": [], "stockfish": []})[r["group"]].append(r)
    num = den = 0.0
    for c in cells.values():
        f, st = c["friction"], c["stockfish"]
        if f and st:
            w = len(f) * len(st) / (len(f) + len(st))
            num += w * (rate(f) - rate(st)); den += w
    return round(num / den, 1) if den else None


def needed_per_group(rows, half_width=5.0):
    """Positions per group for a 95% range of about +/- half_width points on the difference (normal approximation,
    +20% because positions from one game are related)."""
    p = (rate(rows) or 25.0) / 100
    return int(math.ceil(1.2 * 2 * 1.96 ** 2 * p * (1 - p) / (half_width / 100) ** 2))


def write_compare_report(by_version, out):
    """Two engines (v2 vs v4, or v2 vs tree) on the same positions: whose friction picks drew more player mistakes."""
    out.mkdir(parents=True, exist_ok=True)
    vs = list(by_version)
    sums = {v: replay_summary(rows) for v, rows in by_version.items()}
    head = ["Engine", "Friction-style positions", "Mistake rate after friction-style moves",
            "Stockfish-style positions", "Mistake rate after Stockfish's moves", "Difference", "Like-for-like difference"]
    rr = []
    for v in vs:
        f, st, dd, m = sums[v]["friction"], sums[v]["stockfish"], sums[v]["difference"], sums[v]["matched"]
        rr.append([v, f["n"], fmt(f["mistake"]), st["n"], fmt(st["mistake"]),
                   ("n/a" if dd["value"] is None else f"{dd['value']:+.1f}") + fci(dd["ci"], " points"),
                   ("n/a" if m["value"] is None else f"{m['value']:+.1f}") + fci(m["ci"], " points")])
    verdict = "Not enough positions yet."
    if len(vs) == 2:
        a_, b_ = vs
        keys = {(r["player"], r["game"], r["ply"]) for v in vs for r in by_version[v]}
        games = {}
        for v in vs:
            for r in by_version[v]:
                games.setdefault(r["game"], {x: [] for x in vs})[v].append(r)

        def dd(groups):
            rows = {x: [r for gg in groups for r in gg[x] if r["group"] in ("friction", "stockfish")] for x in vs}
            va, vb = matched_diff(rows[b_]), matched_diff(rows[a_])
            return None if va is None or vb is None else va - vb
        val = dd(list(games.values()))
        ci = boot_ci({g: [x] for g, x in games.items()}, dd)
        if val is not None:
            verdict = (f"On the same {len(keys)} positions, {b_}'s friction picks drew {val:+.1f} points more player mistakes "
                       f"(like-for-like) than {a_}'s{fci(ci, ' points')}. ")
            verdict += (f"That range is above 0: {b_} really does cause more mistakes." if ci and ci[0] > 0 else
                        f"That range is below 0: {a_} causes more mistakes." if ci and ci[1] < 0 else
                        "That range includes 0: with this many positions the two engines cannot be told apart yet."
                        if ci else "Too few positions for a range yet.")
    note = ("Both engines were run on exactly the same positions from the players' real games. For each engine, the "
            "'difference' is how much more often the player went wrong after that engine's friction-style move than "
            "after Stockfish's best. The better engine is the one with the bigger difference.")
    parts = [(f"<p class='big'>{html.escape(verdict)}</p><p>{html.escape(note)}</p>", verdict + "\n\n" + note + "\n"),
             ("<h2>Side by side</h2>" + table(head, rr), "## Side by side\n\n" + md_table(head, rr))]
    write(out, f"Replay test: {' vs '.join(vs)} friction engine on the same positions", parts)


# ---------------------------------------------------------------- test 2: stand-in match
def bot_pick(dist, seed_key):
    """Sample a move; the dice depend only on the position, so both games roll the same dice in the same position."""
    rng = random.Random(int(hashlib.md5(seed_key.encode()).hexdigest()[:12], 16))
    moves = sorted(dist, key=lambda m: m.uci())
    x, acc = rng.random(), 0.0
    for m in moves:
        acc += dist[m]
        if x <= acc:
            return m
    return moves[-1]


def play_game(arm, g, a, ev, allie, settings, Engine):
    from .engine_compare import Ctx
    base, inc = parse_tc(g["tc"])
    inc = inc or 0
    spend = max(1.0, 0.025 * base + 0.5 * inc)           # simple clock model: same think time every move
    board = chess.Board()
    clocks = []
    for m in g["moves"][: a.book_plies]:
        board.push(m)
        clocks.append(float(base))
    pl = g["w"] if g["color"] == chess.WHITE else g["b"]
    me = g["b"] if g["color"] == chess.WHITE else g["w"]
    w, b = (pl, me) if g["color"] == chess.WHITE else (me, pl)
    moves = []
    left = {chess.WHITE: float(base), chess.BLACK: float(base)}
    result = None
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < a.max_plies:
        k = len(board.move_stack)
        mover = board.turn
        our_turn = (mover != g["color"])
        if our_turn:
            if arm == "friction":
                pol = get_policy(a.student, pl + a.offset, me + a.offset, g["tc"])
                pol.set_clocks(opp_clock=left[not mover], my_clock=left[mover], opp_last_think=spend - inc)
                d = Engine(ev, pol, settings).choose(board)
                mv, note = d.move, ("Stockfish's best" if d.san == d.best_san else f"friction (best was {d.best_san})")
            else:
                mv = ev.analyse(board, 1, settings.root_depth)[0].move
                note = "Stockfish's best"
            who = "Engine"
        else:
            allie.ctx = Ctx(w + a.offset, b + a.offset, g["tc"], clocks)
            dist = allie.predict(board)
            mv = bot_pick(dist, f"{a.seed}|{board.fen()}")
            note, who = f"bot's chance of this move {100 * dist.get(mv, 0):.0f}%", "Bot"
        q = judge_move(ev, board, mv, a.judge_depth)
        moves.append(dict(no=k // 2 + 1, side="White" if mover == chess.WHITE else "Black", who=who,
                          san=board.san(mv), note=note, **q))
        board.push(mv)
        left[mover] = max(1.0, left[mover] - spend + inc)
        clocks.append(left[mover])
        our_wp = q["after"] if our_turn else 100 - q["after"]
        if our_wp >= 97 or our_wp <= 3:
            result = 1.0 if our_wp >= 97 else 0.0
            break
    if result is None:
        if board.is_game_over(claim_draw=True):
            o = board.outcome(claim_draw=True)
            result = 0.5 if o.winner is None else float(o.winner != g["color"])
        else:
            v = win_pct(ev.value(board, a.judge_depth)) / 100
            result = v if board.turn != g["color"] else 1 - v
    bot = [m for m in moves if m["who"] == "Bot"]
    eng = [m for m in moves if m["who"] == "Engine"]
    return dict(arm=arm, opening=" ".join(chess.Board().variation_san(g["moves"][: a.book_plies]).split()),
                game=g["id"], our_color="White" if g["color"] == chess.BLACK else "Black", score=round(result, 3),
                plies=len(board.move_stack), moves=moves,
                bot_mistakes=sum(10 <= m["lost"] < 20 for m in bot), bot_blunders=sum(m["lost"] >= 20 for m in bot),
                bot_lost=round(sum(m["lost"] for m in bot), 1),
                bot_accuracy=round(statistics.mean(m["accuracy"] for m in bot), 1) if bot else None,
                our_accuracy=round(statistics.mean(m["accuracy"] for m in eng), 1) if eng else None)


def run_match(a):
    from sf_eval import Evaluator
    from .engine_compare import AlliePolicy
    vs = versions(a)
    outs = {v: Path(a.out) / ("match" if len(vs) == 1 else f"match_{v}") for v in vs}
    done = {v: {} for v in vs}
    for v, o in outs.items():
        o.mkdir(parents=True, exist_ok=True)
        (o / "engine.txt").write_text(v)
        if (o / "games.jsonl").exists():
            for r in read_rows(o / "games.jsonl"):
                done[v][(r["player"], r["idx"], r["arm"])] = r
    engines = {v: make_engine(a, v) for v in vs}
    allie = AlliePolicy(a.allie_repo, a.threads) if not a.fake_bot else FakeBot()
    t0 = time.time()

    def save(v, r):
        with open(outs[v] / "games.jsonl", "a") as fout:
            fout.write(json.dumps(r) + "\n")
        done[v][(r["player"], r["idx"], r["arm"])] = r

    with Evaluator(a.engine, a.threads, 512) as ev:
        for pgn, player in zip(a.pgn, a.player):
            games = load_games(pgn, player)
            rng = random.Random(a.seed)
            rng.shuffle(games)
            seen, picked = set(), []
            for g in games:
                key = " ".join(m.uci() for m in g["moves"][: a.book_plies])
                if key not in seen and parse_tc(g["tc"])[0]:
                    seen.add(key); picked.append(g)
                if len(picked) >= a.openings:
                    break
            print(f"\n== {player}: {len(picked)} openings from their games, {1 + len(vs)} games each", flush=True)
            for i, g in enumerate(picked):
                if a.max_hours and time.time() - t0 > a.max_hours * 3600:
                    print(f"\nStopped after {a.max_hours} hours (progress is saved; run the same command again to continue).")
                    break
                # plain Stockfish is the same for every engine version: play it once and share it
                todo = [(v, "stockfish") for v in vs] + [(v, "friction") for v in vs]
                for v, arm in todo:
                    if (player, i, arm) in done[v]:
                        continue
                    if arm == "stockfish":
                        have = [done[x][(player, i, arm)] for x in vs if (player, i, arm) in done[x]]
                        if have:
                            save(v, have[0]); continue
                    allie.cache = {}
                    Engine, settings = engines[v]
                    r = play_game(arm, g, a, ev, allie, settings, Engine)
                    r.update(player=player, idx=i)
                    save(v, r)
                    label = "stockfish" if arm == "stockfish" else f"friction {v}"
                    print(f"  opening {i + 1}/{len(picked)} {label:<12}: engine scored {r['score']:.2f}, bot made "
                          f"{r['bot_mistakes']} mistakes + {r['bot_blunders']} blunders, bot accuracy {r['bot_accuracy']}% "
                          f"[{time.time() - t0:.0f}s]", flush=True)
    for v in vs:
        write_match_report([r for r in done[v].values() if r["player"] in a.player], outs[v])


class FakeBot:
    """Tests only: a bot that plays uniformly at random."""
    cache, ctx = {}, None

    def predict(self, board):
        ms = list(board.legal_moves)
        return {m: 1 / len(ms) for m in ms}


def match_summary(rows):
    pairs = {}
    for r in rows:
        pairs.setdefault((r["player"], r["idx"]), {})[r["arm"]] = r
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    keyed = {k: [v] for k, v in pairs.items()}
    s = {"pairs": len(pairs)}
    for arm in ("friction", "stockfish"):
        rs = [v[arm] for v in pairs.values()]
        s[arm] = dict(score=round(100 * statistics.mean(r["score"] for r in rs), 1) if rs else None,
                      wins=sum(r["score"] >= 0.75 for r in rs), draws=sum(0.25 < r["score"] < 0.75 for r in rs),
                      losses=sum(r["score"] <= 0.25 for r in rs),
                      bot_mistakes=round(statistics.mean(r["bot_mistakes"] + r["bot_blunders"] for r in rs), 2) if rs else None,
                      bot_blunders=round(statistics.mean(r["bot_blunders"] for r in rs), 2) if rs else None,
                      bot_accuracy=round(statistics.mean(r["bot_accuracy"] for r in rs if r["bot_accuracy"] is not None), 1) if rs else None,
                      our_accuracy=round(statistics.mean(r["our_accuracy"] for r in rs if r["our_accuracy"] is not None), 1) if rs else None)
    sd = lambda f: (lambda vs: round(statistics.mean(f(v) for v in vs), 2) if vs else None)
    for arm in ("friction", "stockfish"):
        rs = [v[arm] for v in pairs.values()]
        bm = [m for r in rs for m in r["moves"] if m["who"] == "Bot"]
        s[arm]["bot_moves"] = len(bm)
        s[arm]["mist_per10"] = round(10 * sum(m["lost"] >= 10 for m in bm) / len(bm), 2) if bm else None
        s[arm]["lost_per_move"] = round(statistics.mean(m["lost"] for m in bm), 2) if bm else None
        wins = [r["plies"] for r in rs if r["score"] >= 0.97]
        s[arm]["plies_to_win"] = round(statistics.mean(wins), 1) if wins else None
    s["score_diff"] = dict(value=sd(lambda v: 100 * (v[0]["friction"]["score"] - v[0]["stockfish"]["score"]))(list(keyed.values())),
                           ci=boot_ci(keyed, sd(lambda v: 100 * (v["friction"]["score"] - v["stockfish"]["score"]))))
    s["mistake_diff"] = dict(value=sd(lambda v: (v[0]["friction"]["bot_mistakes"] + v[0]["friction"]["bot_blunders"]
                                                - v[0]["stockfish"]["bot_mistakes"] - v[0]["stockfish"]["bot_blunders"]))(list(keyed.values())),
                             ci=boot_ci(keyed, sd(lambda v: (v["friction"]["bot_mistakes"] + v["friction"]["bot_blunders"]
                                                - v["stockfish"]["bot_mistakes"] - v["stockfish"]["bot_blunders"]))))
    return s


# ---------------------------------------------------------------- readable reports
CSS = """body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#1d1d1f;line-height:1.45}
h1{font-size:26px}h2{font-size:20px;margin-top:32px}table{border-collapse:collapse;margin:8px 0 16px;font-size:14px}
th,td{border:1px solid #ddd;padding:5px 9px;text-align:left}th{background:#f4f4f6}.big{font-size:17px;background:#f6f8ff;border-left:4px solid #3a5bd9;padding:10px 14px}
.Good{color:#1a7f37}.Inaccuracy{color:#9a6700}.Mistake{color:#d1580b;font-weight:600}.Blunder{color:#cf222e;font-weight:700}
details{margin:6px 0}summary{cursor:pointer}.muted{color:#666;font-size:13px}"""

LEGEND = [("Win chance", "Stockfish's evaluation turned into the mover's chance of winning (0-100%), as on Lichess."),
          ("Win chance lost", "How much win chance a move gave away compared with the best move. 0 = as good as the best move."),
          ("Accuracy", "Lichess-style score for one move from 0 to 100: 100 = best move, about 64 = lost 10%, about 40 = lost 20%."),
          ("Good / Inaccuracy / Mistake / Blunder", "Lost under 5% / 5 to 10% / 10 to 20% / 20% or more win chance."),
          ("Mistake rate", "Share of answers that were a Mistake or a Blunder (lost 10% or more win chance)."),
          ("95% range", "Where the true number most likely lies given this many games. If a difference's range includes 0, "
                        "the test cannot tell the two apart yet.")]


def fmt(v, unit="%"):
    return "n/a" if v is None else f"{v:.1f}{unit}"


def fci(ci, unit="%"):
    return "" if not ci else f" (95% range {ci[0]:.1f} to {ci[1]:.1f}{unit})"


def table(head, rows):
    h = "<table><tr>" + "".join(f"<th>{html.escape(str(x))}</th>" for x in head) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>"
    return h + "</table>"


def md_table(head, rows):
    clean = lambda x: __import__("re").sub(r"<[^>]+>", "", str(x))
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join(
        "| " + " | ".join(clean(x) for x in r) + " |\n" for r in rows)


def lv(q):
    return f'<span class="{q["level"]}">{q["level"]}</span>'


def write(out, title, parts):
    ver = out / "engine.txt" if (out / "engine.txt").exists() else out.parent / "engine.txt"
    if ver.exists():
        title += f" (friction engine {ver.read_text().strip()})"
    body = "".join(p[0] for p in parts)
    (out / "report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                                     f"<style>{CSS}</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>")
    (out / "report.md").write_text(f"# {title}\n\n" + "\n".join(p[1] for p in parts))
    print(f"\nreport: {out / 'report.html'} (open in a browser)  and  {out / 'report.md'}")


def legend_part():
    return (("<h2>What the numbers mean</h2>" + table(["Term", "Meaning"], LEGEND)),
            "## What the numbers mean\n\n" + md_table(["Term", "Meaning"], LEGEND))


def write_replay_report(rows, out):
    s = replay_summary(rows)
    f, st, dd = s["friction"], s["stockfish"], s["difference"]
    if f["n"] and st["n"]:
        verdict = (f"After a friction-style move the player made a mistake {fmt(f['mistake'])} of the time, after "
                   f"Stockfish's move {fmt(st['mistake'])}: a difference of {dd['value']:+.1f} points{fci(dd['ci'], ' points')}. ")
        verdict += ("That range is above 0: friction moves really did draw more mistakes." if dd["ci"] and dd["ci"][0] > 0 else
                    "That range includes 0, so with this many positions we cannot yet say friction moves draw more mistakes."
                    if dd["ci"] else "Too few positions for a range yet.")
    else:
        verdict = "Not enough positions where the real move matched exactly one of the two picks yet."
    m = s["matched"]
    if m["value"] is not None:
        verdict += (f" Like-for-like (only comparing positions of the same game speed, stage of the game and evaluation): "
                    f"{m['value']:+.1f} points{fci(m['ci'], ' points')}.")
    verdict += (f" For a 95% range of about plus or minus 5 points, each group needs about {s['needed']} positions; "
                f"there are {f['n']} and {st['n']}.")
    small = min(f["n"], st["n"])
    if small < 30:
        verdict += (f" Note: only {f['n']} and {st['n']} positions are in the two compared groups; under about 30 each, "
                    "a result can easily be luck, so treat it as a first look.")
    how = ("How it works: we take positions from the player's real games where it was their OPPONENT's turn. The engine "
           "says which move it would play there (the friction pick) and Stockfish says its best move. Then we look at the "
           "move the opponent really played, and at the player's real answer to that move, graded by Stockfish. If the "
           "opponent's real move was the friction pick, the player's answer counts in the friction group; if it was "
           "Stockfish's move, in the Stockfish group. Positions where both picks were the same move, or the opponent "
           "played something else, are shown but not compared.")
    parts = [(f"<p class='big'>{html.escape(verdict)}</p><p>{html.escape(how)}</p>", verdict + "\n\n" + how + "\n"),
             ("<p class='muted'>Positions: the player's opponent to move, in the player's games. 'Friction-style' = the "
              "opponent really played the engine's friction pick (and it was not Stockfish's best). 'Stockfish-style' = "
              "they played Stockfish's best (and the friction pick was different).</p>",
              "Positions: the player's opponent to move, in the player's games. 'Friction-style' = the opponent really "
              "played the engine's friction pick (not Stockfish's best). 'Stockfish-style' = they played Stockfish's best.\n")]
    head = ["The opponent's real move was...", "Positions", "Player's mistake rate", "Blunder rate", "Avg win chance lost"]
    extra = {}
    for grp in ("same", "other"):
        rs = [r for r in rows if r["group"] == grp]
        extra[grp] = (len(rs), rate(rs), rate(rs, "blunder"),
                      round(statistics.mean(r["reply"]["lost"] for r in rs), 1) if rs else None)
    rr = [["the friction pick (not Stockfish's best)", f["n"], fmt(f["mistake"]) + fci(f["ci"]), fmt(f["blunder"]), fmt(f["avg_lost"])],
          ["Stockfish's best (not the friction pick)", st["n"], fmt(st["mistake"]) + fci(st["ci"]), fmt(st["blunder"]), fmt(st["avg_lost"])],
          ["the move both agreed on (not compared)", extra["same"][0], fmt(extra["same"][1]), fmt(extra["same"][2]), fmt(extra["same"][3])],
          ["something else (not compared)", extra["other"][0], fmt(extra["other"][1]), fmt(extra["other"][2]), fmt(extra["other"][3])]]
    parts.append(("<h2>Main result</h2>" + table(head, rr), "## Main result\n\n" + md_table(head, rr)))
    head = ["Engine said the reply was risky", "Positions", "Engine's forecast: chance of a 15%+ error",
            "What really happened: 15%+ errors"]
    rr = [[b["band"], b["n"], fmt(b["forecast"]), fmt(b["real"]) + fci(b["ci"])] for b in s["forecast_bands"]]
    parts.append(("<h2>Does the engine know when a move is risky for them?</h2><p class='muted'>For every position where the "
                  "real move was one of the engine's candidates: the engine's forecast that the player gives away 15%+ win "
                  "chance, against what the player really did. Good forecasts rise from top to bottom in both columns.</p>"
                  + table(head, rr), "## Does the engine know when a move is risky for them?\n\n" + md_table(head, rr)))
    sp = ["Game speed", "Positions", "Friction-style: mistake rate", "Stockfish-style: mistake rate"]
    spr = []
    for name in ("bullet", "blitz", "rapid or slower"):
        rs = [r for r in rows if speed_of(r) == name]
        if rs:
            ps = replay_summary(rs)
            spr.append([name, len(rs), f"{fmt(ps['friction']['mistake'])} of {ps['friction']['n']}",
                        f"{fmt(ps['stockfish']['mistake'])} of {ps['stockfish']['n']}"])
    if spr:
        parts.append(("<h2>By game speed</h2><p class='muted'>Bullet games have many time-scramble errors; if the "
                      "difference only shows in bullet, it may be about the clock, not the move.</p>" + table(sp, spr),
                      "## By game speed\n\n" + md_table(sp, spr)))
    per = ["Player", "Positions", "Friction-style: mistake rate", "Stockfish-style: mistake rate"]
    pr = []
    for p in sorted({r["player"] for r in rows}):
        ps = replay_summary([r for r in rows if r["player"] == p])
        pr.append([p, sum(r["player"] == p for r in rows), f"{fmt(ps['friction']['mistake'])} of {ps['friction']['n']}",
                   f"{fmt(ps['stockfish']['mistake'])} of {ps['stockfish']['n']}"])
    parts.append(("<h2>Per player</h2>" + table(per, pr), "## Per player\n\n" + md_table(per, pr)))
    head = ["Player", "Move", "Opponent played", "Friction pick", "Stockfish best", "Player answered", "Win chance lost",
            "Accuracy", "Level"]
    rr = [[r["player"], f"{r['move_no']}{'.' if r['side'] == 'White' else '...'}", r["real"], r["friction"], r["stockfish"],
           r["player_reply"], fmt(r["reply"]["lost"]), fmt(r["reply"]["accuracy"], ""), lv(r["reply"])]
          for r in sorted(rows, key=lambda r: (r["player"], r["date"], r["ply"]))]
    parts.append(("<h2>Every position</h2><details><summary>Show all positions</summary>" + table(head, rr) + "</details>",
                  "## Every position\n\n" + md_table(head, rr)))
    parts.append(legend_part())
    parts.append(("<h2>What this test can and cannot show</h2><ul><li>It uses real moves by real people, so no model "
                  "decides who blundered.</li><li>But people chose those moves themselves: positions where they happened to "
                  "play the friction move can differ from the others, so a difference is a hint, not proof.</li><li>Only "
                  "positions where the real move matched one pick count, so the groups are smaller than the total.</li></ul>",
                  "## What this test can and cannot show\n\n- Real moves by real people: no model decides who blundered.\n"
                  "- People chose those moves themselves, so a difference is a hint, not proof.\n"
                  "- Only positions where the real move matched one of the two picks count.\n"))
    write(out, "Replay test: do players err more after friction moves?", parts)
    print("\n" + verdict)


def write_match_report(rows, out):
    s = match_summary(rows)
    f, st = s["friction"], s["stockfish"]
    if not s["pairs"]:
        print("no finished pairs of games yet"); return
    sd, md = s["score_diff"], s["mistake_diff"]
    verdict = (f"Over {s['pairs']} openings played twice, the friction engine scored {fmt(f['score'])} against the bot and plain "
               f"Stockfish {fmt(st['score'])} (difference {sd['value']:+.1f} points{fci(sd['ci'], ' points')}). The bot made "
               f"{f['mist_per10']:.1f} mistakes or blunders per 10 of its moves against the friction engine and {st['mist_per10']:.1f} "
               f"against Stockfish (per game: {f['bot_mistakes']:.1f} vs {st['bot_mistakes']:.1f}, difference "
               f"{md['value']:+.2f}{fci(md['ci'], '')}). ")
    verdict += ("The friction engine did better." if sd["ci"] and sd["ci"][0] > 0 else
                "Stockfish did better." if sd["ci"] and sd["ci"][1] < 0 else
                "The score ranges overlap: more games are needed to tell them apart.")
    if (f["score"] or 0) >= 90 and (st["score"] or 0) >= 90:
        verdict += (" Both sides won almost every game (Stockfish is far stronger than the bot), so the score cannot "
                    "separate them: look at the bot's mistakes per 10 moves and how fast the wins came instead.")
    parts = [(f"<p class='big'>{html.escape(verdict)}</p>", verdict + "\n")]
    head = ["", "Friction engine", "Plain Stockfish"]
    rr = [["Score (100 = win every game)", fmt(f["score"]), fmt(st["score"])],
          ["Wins / draws / losses", f"{f['wins']} / {f['draws']} / {f['losses']}", f"{st['wins']} / {st['draws']} / {st['losses']}"],
          ["Bot's mistakes + blunders per game", f"{f['bot_mistakes']:.2f}", f"{st['bot_mistakes']:.2f}"],
          ["Bot's blunders per game", f"{f['bot_blunders']:.2f}", f"{st['bot_blunders']:.2f}"],
          ["Bot's mistakes + blunders per 10 bot moves (fair even when games have different lengths)",
           f"{f['mist_per10']:.2f}", f"{st['mist_per10']:.2f}"],
          ["Bot's average win chance lost per move", fmt(f["lost_per_move"]), fmt(st["lost_per_move"])],
          ["Average game length of the wins, in plies (shorter = the bot cracked sooner)",
           fmt(f["plies_to_win"], ""), fmt(st["plies_to_win"], "")],
          ["Bot's average accuracy", fmt(f["bot_accuracy"], ""), fmt(st["bot_accuracy"], "")],
          ["Our side's average accuracy", fmt(f["our_accuracy"], ""), fmt(st["our_accuracy"], "")]]
    parts.append(("<h2>Main result</h2>" + table(head, rr), "## Main result\n\n" + md_table(head, rr)))
    gh = ["Player", "Opening", "We played", "Friction: score", "Friction: bot mistakes+blunders", "Stockfish: score",
          "Stockfish: bot mistakes+blunders"]
    pairs = {}
    for r in rows:
        pairs.setdefault((r["player"], r["idx"]), {})[r["arm"]] = r
    gr = [[p, v["friction"]["opening"], v["friction"]["our_color"], f"{v['friction']['score']:.2f}",
           v["friction"]["bot_mistakes"] + v["friction"]["bot_blunders"], f"{v['stockfish']['score']:.2f}",
           v["stockfish"]["bot_mistakes"] + v["stockfish"]["bot_blunders"]] for (p, i), v in sorted(pairs.items()) if len(v) == 2]
    parts.append(("<h2>Game by game</h2>" + table(gh, gr), "## Game by game\n\n" + md_table(gh, gr)))
    mh = ["Move", "Who", "Move played", "Why / how likely", "Win chance before", "Win chance lost", "Accuracy", "Level"]
    h_all, m_all = "<h2>Every move of every game</h2>", "## Every move of every game\n"
    for (p, i), v in sorted(pairs.items()):
        for arm in ("friction", "stockfish"):
            if arm not in v:
                continue
            g = v[arm]
            mr = [[f"{m['no']}{'.' if m['side'] == 'White' else '...'}", m["who"], m["san"], m["note"], fmt(m["before"]),
                   fmt(m["lost"]), fmt(m["accuracy"], ""), lv(m)] for m in g["moves"]]
            title = (f"{p}, opening {i + 1} ({g['opening']}), {'friction engine' if arm == 'friction' else 'plain Stockfish'} "
                     f"as {g['our_color']}: score {g['score']:.2f}, bot mistakes+blunders {g['bot_mistakes'] + g['bot_blunders']}")
            h_all += f"<details><summary>{html.escape(title)}</summary>{table(mh, mr)}</details>"
            m_all += f"\n### {title}\n\n" + md_table(mh, mr)
    parts.append((h_all, m_all))
    parts.append(legend_part())
    parts.append(("<h2>What this test can and cannot show</h2><ul><li>Both sides of each pair start from the same opening and the "
                  "bot rolls the same dice in the same position, so the only difference is our side's moves.</li><li>The bot is "
                  "Allie imitating the player's rating and time control, not the player. Our engine's model (s6v2) was taught by "
                  "Allie, so the bot may be easier for it to read than a real person: treat a win here as an upper bound.</li>"
                  "<li>Clocks are simulated (same think time every move), so time trouble is not realistic.</li></ul>",
                  "## What this test can and cannot show\n\n- Same opening and same bot dice in both games of a pair.\n"
                  "- The bot is Allie imitating the player, not the player; s6v2 was taught by Allie, so this is an upper bound.\n"
                  "- Clocks are simulated.\n"))
    write(out, "Stand-in match: friction engine vs plain Stockfish against a bot that plays like the player", parts)
    print("\n" + verdict)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    from .policy import DEFAULT_MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["replay", "match", "report"])
    ap.add_argument("--pgn", action="append", default=[])
    ap.add_argument("--player", action="append", default=[])
    ap.add_argument("--student", default=str(DEFAULT_MODEL))
    ap.add_argument("--engine", help="Stockfish path")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--root-depth", type=int, default=16)
    ap.add_argument("--reply-depth", type=int, default=12)
    ap.add_argument("--engine-version", default="v2",
                    help="v2 = one opponent reply ahead; v4 = line search, two decisions deep; tree = prep-tree line value "
                         "(prep/tree_rank.py); 'v2,v4' or 'v2,tree' = both on the same positions/openings")
    ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly after this many hours (0 = no limit)")
    ap.add_argument("--filter-depth", type=int, default=0,
                    help="replay: cheap Stockfish depth to skip positions that can never be compared (0 = off)")
    ap.add_argument("--inner-depth", type=int, default=12, help="v4 / tree: Stockfish depth inside the lines")
    ap.add_argument("--tree-moves", type=int, default=3, help="tree: our decisions per line, root included")
    ap.add_argument("--tree-lines", type=int, default=3, help="tree: root moves compared")
    ap.add_argument("--tree-replies", type=int, default=3, help="tree: their replies followed per turn")
    ap.add_argument("--tree-min-reach", type=float, default=0.10, help="tree: drop branches less likely than this")
    ap.add_argument("--judge-depth", type=int, default=14, help="Stockfish depth used to grade moves")
    ap.add_argument("--offset", type=int, default=0, help="rating offset added for the models (e.g. Chess.com -> Lichess)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/friction_tests")
    ap.add_argument("--since", default="2026-10-01", help="replay: only games from this date ('' = all)")
    ap.add_argument("--positions", type=int, default=150, help="replay: positions per player")
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--max-ply", type=int, default=80)
    ap.add_argument("--openings", type=int, default=15, help="match: openings per player (each played twice)")
    ap.add_argument("--book-plies", type=int, default=8, help="match: plies copied from the player's real game")
    ap.add_argument("--max-plies", type=int, default=90, help="match: stop and score by Stockfish after this many plies")
    ap.add_argument("--allie-repo", default="yimingzhang/allie-2.0")
    ap.add_argument("--fake-bot", action="store_true", help="tests: random bot instead of Allie")
    a = ap.parse_args(argv)
    if len(a.pgn) != len(a.player):
        ap.error("give one --player per --pgn")
    if a.test == "replay":
        run_replay(a)
    elif a.test == "match":
        run_match(a)
    else:
        reps = {}
        for t, fn, name in (("replay", write_replay_report, "positions.jsonl"), ("match", write_match_report, "games.jsonl")):
            for p in sorted(Path(a.out).glob(f"{t}*/{name}")):
                rows = read_rows(p)
                fn(rows, p.parent)
                if t == "replay" and p.parent.name.startswith("replay_"):
                    reps[p.parent.name[len("replay_"):]] = rows
        if len(reps) > 1:
            write_compare_report(reps, Path(a.out) / "replay_compare")


if __name__ == "__main__":
    main()
