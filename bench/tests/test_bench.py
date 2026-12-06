"""python -m pytest tests -q   (needs maia2 + torch; no weights, network or Stockfish).
Maia-3 and Allie tests run only if their packages import; Allie is faked by a stub."""
import io, json, random, sys, zipfile
from pathlib import Path

import chess, chess.pgn, pytest, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_testset as bt   # noqa: E402
import common                # noqa: E402
import predictors            # noqa: E402
import report                # noqa: E402
import run_benchmark as rb   # noqa: E402


def rand_game(rng, plies=50):
    b = chess.Board(); moves = []
    for _ in range(plies):
        ms = list(b.legal_moves)
        if not ms or b.is_game_over():
            break
        m = rng.choice(ms); b.push(m); moves.append(m)
    return moves


def pgn(rng, n, date="2026.11.10", w=2500, b=2600, event="Open", tc="5400+30", clocks=True, moves=None):
    out = []
    for i in range(n):
        g = chess.pgn.Game(); node = g; t = 5400
        for m in (moves or rand_game(rng)):
            node = node.add_variation(m)
            if clocks:
                t -= 30; node.set_clock(t)
        g.headers.update({"Event": event, "Date": date, "WhiteElo": str(w), "BlackElo": str(b),
                          "TimeControl": tc, "White": f"P{i}", "Black": f"Q{i}"})
        out.append(str(g) + "\n\n")
    return "".join(out)


def test_build_filters_and_exclusion(tmp_path):
    rng = random.Random(0)
    shared = rand_game(rng)
    train_rec = {"w": 2500, "b": 2600, "m": " ".join(m.uci() for m in shared), "s": "twic"}
    (tmp_path / "elite_games.jsonl").write_text(json.dumps(train_rec) + "\n")
    kept = pgn(rng, 30)
    text = (kept                                                     # kept
            + pgn(rng, 5, date="2026.10.20")                         # before cut-off
            + pgn(rng, 5, date="2026.??.??")                         # no date
            + pgn(rng, 5, w=2300)                                    # too weak
            + pgn(rng, 5, event="World Blitz", tc="180+2")           # fast
            + pgn(rng, 1, moves=shared))                             # in our training data
    dup = kept                                                       # same 30 games again: duplicates
    z = tmp_path / "twic9999g.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.pgn", text); zf.writestr("b.pgn", dup)
    out = tmp_path / "t.jsonl"
    bt.main(["--pgn", str(z), "--exclude", str(tmp_path / "elite_games.jsonl"), "--out", str(out)])
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    c = meta["counts"]
    assert meta["written"] == 30 and c["before_cutoff"] == 5 and c["no_date"] == 5 and c["rating"] == 5
    assert c["not_classical"] == 5 and c["in_our_training_data"] == 1 and c["duplicate"] == 30
    recs = [json.loads(l) for l in open(out)]
    assert all("White" not in json.dumps(r) and r["clk"] and r["tc"] == "5400+30" for r in recs)
    assert len(recs[0]["clk"]) == len(recs[0]["m"].split())


def test_tc_class():
    assert bt.tc_class({"TimeControl": "40/5400:1800+30"}) == "classical"
    assert bt.tc_class({"TimeControl": "900+10"}) == "rapid"
    assert bt.tc_class({"Event": "Champions Rapid", "TimeControl": "?"}) == "fast"
    assert bt.tc_class({"TimeControl": "?"}) == "unknown"


def test_chosen_plies_stable():
    g = {"m": " ".join(m.uci() for m in rand_game(random.Random(3), 60))}
    a = common.chosen_plies(g, 10, 20, 0)
    assert a == common.chosen_plies(dict(g), 10, 20, 0) and len(a) == 20 and min(a) >= 10


def tiny_maia2():
    from maia2.main import MAIA2Model
    from maia2.utils import Config, create_elo_dict, get_all_possible_moves
    cfg = Config(dict(input_channels=18, dim_cnn=8, num_blocks_cnn=1, vit_length=16, dim_vit=32,
                      num_blocks_vit=1, elo_dim=16))
    torch.manual_seed(0)
    return MAIA2Model(len(get_all_possible_moves()), create_elo_dict(), cfg)


@pytest.fixture
def testset(tmp_path):
    rng = random.Random(5)
    p = tmp_path / "g.pgn"; p.write_text(pgn(rng, 6))
    out = tmp_path / "t.jsonl"
    bt.main(["--pgn", str(p), "--out", str(out)])
    return out


class StubAllie:
    """Stands in for allie's Allie class: checks the call shape, returns uniform probabilities."""
    calls = []

    def predict(self, moves, white_elo, black_elo, time_control, clocks):
        assert len(clocks) == len(moves) and isinstance(moves, list)
        StubAllie.calls.append((len(moves), time_control, clocks[-1] if clocks else None))
        b = chess.Board()
        for u in moves:
            b.push_uci(u)
        legal = [m.uci() for m in b.legal_moves]
        return {u: 1 / len(legal) for u in legal}


def test_run_and_report_with_maia2_elite_and_stub_allie(tmp_path, testset, monkeypatch):
    res = tmp_path / "res"
    orig = predictors.Maia2Predictor.__init__

    def init(self, maia_type="rapid", checkpoint=None, device="auto", save_root=".", batch_size=256, net=None):
        orig(self, maia_type, checkpoint, "cpu", save_root, batch_size, net=tiny_maia2())
    monkeypatch.setattr(predictors.Maia2Predictor, "__init__", init)

    def allie_init(self, repo, device="auto", int8=None, use_clock=True, threads=None):
        self.m, self.use_clock, self.device = StubAllie(), use_clock, "cpu"
    monkeypatch.setattr(predictors.AlliePredictor, "__init__", allie_init)

    # an "elite checkpoint" = the tiny model with different weights
    net = tiny_maia2(); [torch.nn.init.normal_(p_) for p_ in net.fc_1.parameters()]
    ck = tmp_path / "elite_base.pt"; torch.save({"model_state_dict": net.state_dict()}, ck)

    common_args = ["--testset", str(testset), "--out-dir", str(res), "--per-game", "8"]
    rb.main(["--model", "maia2", *common_args])
    rb.main(["--model", "elite", "--elite-checkpoint", str(ck), *common_args])
    rb.main(["--model", "allie-2.1", *common_args])
    rb.main(["--model", "maia2", *common_args])            # resume: nothing new
    rows = common.read_jsonl(res / "maia2.jsonl")
    assert len(rows) == 6 * 8 and all(0 <= r["p"] <= 1 for r in rows)
    e = common.read_jsonl(res / "elite.jsonl")
    assert [r["p"] for r in e] != [r["p"] for r in rows]     # checkpoint was really loaded
    al = common.read_jsonl(res / "allie-2.1.jsonl")
    assert all(abs(r["entropy"] - __import__("math").log(r["p"] ** -1)) < 1e-3 for r in al)  # uniform
    assert all(tc == "5400+30" and c is not None for _, tc, c in StubAllie.calls)    # clocks passed
    report.main(["--results", str(res), "--testset", str(testset), "--per-game", "8", "--reps", "50"])
    txt = (res / "report.md").read_text()
    assert "| elite |" in txt and "| allie-2.1 |" in txt and "Non-trivial" in txt


def test_maia2_probabilities_are_legal_and_sum_to_one():
    m = predictors.Maia2Predictor(net=tiny_maia2(), device="cpu")
    b = chess.Board(); b.push_uci("e2e4")
    d = m.boards_dists([(b, 2600, 2500)])[0]
    assert set(d) == {x.uci() for x in b.legal_moves} and abs(sum(d.values()) - 1) < 1e-5


def test_maia3_random_weights(tmp_path, monkeypatch):
    m3 = pytest.importorskip("maia3.uci")
    from maia3.models import MAIA3Model

    def fake_load(self):
        torch.manual_seed(0); self.model = MAIA3Model(self.cfg).eval()
    monkeypatch.setattr(m3.Maia3UCIEngine, "ensure_model_loaded", fake_load)
    p = predictors.Maia3Predictor("5m", device="cpu")
    g = {"w": 2500, "b": 2600, "m": " ".join(m.uci() for m in rand_game(random.Random(9), 30))}
    ds = p.game_dists(g, [10, 11, 20])
    b = chess.Board()
    for u in g["m"].split()[:11]:
        b.push_uci(u)
    assert set(ds[1]) == {x.uci() for x in b.legal_moves} and abs(sum(ds[1].values()) - 1) < 1e-5
    # history matters: same board, different history -> different distribution is allowed; just run it
    assert len(p.boards_dists([(b, 2600, 2500)])[0]) == b.legal_moves.count()


def test_label_positions_logic():
    import label_positions as lp

    class FakeEngine:
        def analyse(self, board, limit, multipv=None, root_moves=None):
            S = chess.engine.PovScore
            if root_moves:
                return {"score": S(chess.engine.Cp(-40), board.turn), "pv": root_moves}
            ms = list(board.legal_moves)
            return [{"score": S(chess.engine.Cp(120), board.turn), "pv": [ms[0]]},
                    {"score": S(chess.engine.Cp(100), board.turn), "pv": [ms[1]]}]
    b = chess.Board()
    first, second = [m.uci() for m in list(b.legal_moves)[:2]]
    other = [m.uci() for m in b.legal_moves][5]
    lim = chess.engine.Limit(depth=1)
    assert lp.label(FakeEngine(), b.fen(), first, lim)["loss"] == 0
    r = lp.label(FakeEngine(), b.fen(), other, lim)
    assert r["loss"] == 160 and r["imperfect"] and not r["trivial"]
    assert lp.label(FakeEngine(), b.fen(), second, lim)["loss"] == 20


def test_speed_script(tmp_path, testset, monkeypatch):
    import speed
    orig = predictors.Maia2Predictor.__init__
    monkeypatch.setattr(predictors.Maia2Predictor, "__init__",
                        lambda self, *a, **k: orig(self, device="cpu", net=tiny_maia2()))
    out = tmp_path / "speed.jsonl"
    speed.main(["--model", "maia2", "--testset", str(testset), "--n", "8", "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["next_move_ms"]["median"] > 0 and r["batched_ms_per_pos"] > 0 and r["peak_rss_mb"] > 0
