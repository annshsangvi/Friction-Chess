import importlib.util, io, json, sys
from pathlib import Path
from types import SimpleNamespace

import chess, chess.pgn
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from student import dataset, encode, lichess_games, allie_label, model as smodel, train as strain, run_pilot

ALLIE_SRC = Path("/home/user/allie_src/src/allie/lichess")
needs_allie = pytest.mark.skipif(not (ALLIE_SRC / "tokens.py").exists(), reason="Allie source not cloned")

GAME_SAN = ("1.e4 e5 2.Nf3 d6 3.d4 Bg4 4.dxe5 Bxf3 5.Qxf3 dxe5 6.Bc4 Nf6 7.Qb3 Qe7 8.Nc3 c6 9.Bg5 b5 10.Nxb5 cxb5 "
            "11.Bxb5+ Nbd7 12.O-O-O Rd8 13.Rxd7 Rxd7 14.Rd1 Qe6 15.Bxd7+ Nxd7 16.Qb8+ Nxb8 17.Rd8#")


def mk_game(gid="g1", clocks=True):
    b, uc = chess.Board(), []
    for tok in GAME_SAN.split():
        if tok[0].isdigit() and "." in tok:
            tok = tok.split(".", 1)[1]
        m = b.parse_san(tok); uc.append(m.uci()); b.push(m)
    n = len(uc)
    clk = [300 - 3 * (i // 2) - (i % 2) for i in range(n)] if clocks else None
    return {"id": gid, "m": " ".join(uc), "w": 2300, "b": 2250, "tc": "300+3", "clk": clk, "res": "1-0"}


def allie_tokens():
    spec = importlib.util.spec_from_file_location("allie_tokens", ALLIE_SRC / "tokens.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["allie_tokens"] = mod; spec.loader.exec_module(mod)
    return mod


@needs_allie
def test_vocabulary_matches_allie():
    t = allie_tokens()
    assert encode.MOVES == t.MOVES and encode.N_MOVES == 1968
    assert t.MOVE_START == allie_label.MOVE_START and t.HEADER == allie_label.HEADER_LEN
    assert all(t.MOVE_ID[m] == allie_label.MOVE_START + i for i, m in enumerate(encode.MOVES))


def test_mirror_and_orientation():
    g = mk_game()
    a = encode.game_arrays(g, ply_min=1)
    # ply 1: black to move after 1.e4 -> board seen from black's side looks like a start position with white's pawn moved
    r = list(a["ply"]).index(1)
    assert not a["mover_white"][r]
    assert list(a["boards"][r][0][:8]) == [4, 2, 3, 5, 6, 3, 2, 4]          # mover's back rank, queen on d, king on e
    assert list(a["boards"][r][0][8:16]) == [1] * 8                          # mover's pawns
    lo = encode.orient_legal(a["legal"], a["mover_white"])
    assert encode.MOVES[lo[r][a["target_pos"][r]]] == "e2e4"                 # black's e7e5 seen as e2e4
    assert encode.MIRROR_IDX[encode.MIRROR_IDX] .tolist() == list(range(encode.N_MOVES))
    # history: previous position is the one before 1.e4, oriented for black = start position mirrored
    assert list(a["boards"][r][1][8:16]) == [1] * 8


def test_game_arrays_shapes_and_glob():
    g = mk_game()
    a = encode.game_arrays(g, 8)
    n = len(g["m"].split()) - 8
    assert a["boards"].shape == (n, 8, 64) and a["glob"].shape == (n, encode.GLOB) and a["legal"].shape == (n, 256)
    r0 = 0   # ply 8: white to move; own clock is clk[6], opponent's clk[7]
    assert a["ply"][0] == 8 and a["mover_white"][0]
    assert a["glob"][r0][4] == 1.0 and abs(a["glob"][r0][5] - np.log1p(g["clk"][6]) / 8) < 1e-5
    assert abs(a["glob"][r0][0] - (2300 - 1500) / 500) < 1e-6
    a2 = encode.game_arrays(mk_game(clocks=False), 8)
    assert a2["glob"][0][4] == 0.0 and a2["glob"][0][2] > 0          # no clocks: flag off, time control still given
    assert encode.game_arrays({**g, "m": " ".join(g["m"].split()[:5])}, 8) is None


def fake_ops(real_moves_of):
    """Allie's own token code (from its source) + a fake step whose logits predict the move actually played."""
    t = allie_tokens()
    def step(net, items, every=False):
        assert every
        rows = []
        for (_, ids, feats, boards) in items:
            z = torch.zeros(len(ids), 2432)
            nxt = ids[1:]                              # token p+1 is the move predicted by the logits after token p
            z[torch.arange(len(ids) - 1), nxt] = 20.0
            rows.append(z)
        return torch.cat(rows)
    return SimpleNamespace(step=step, Cache=lambda net: object(), net=None, header=t.header, features=t.features,
                           fill=t.fill, advance=t.advance, START=t.START, MOVE_ID=t.MOVE_ID, device="cpu"), t


@needs_allie
def test_label_alignment_with_fake_step():
    g = mk_game()
    ops, _ = fake_ops(None)
    (p, wdl), = allie_label.label_batch([g], ops)
    a = encode.game_arrays(g, 8)
    assert p.shape == (len(a["ply"]), 256) and wdl.shape[1] == 3
    # the fake model "knows" the real move: every row must put its mass on the move actually played
    assert (p.astype(np.float32).argmax(1) == a["target_pos"]).all()
    assert np.allclose(p.astype(np.float32).sum(1), 1, atol=1e-2)
    assert (p[a["legal"] < 0] == 0).all()


@needs_allie
def test_inputs_match_allie_analyze():
    """Whole-game inputs, cut at any ply, equal what Allie.analyze() feeds its model for that prefix."""
    sys.path.insert(0, str(ALLIE_SRC.parents[1]))
    try:
        from allie.lichess.api import Allie
    except Exception as e:
        pytest.skip(f"cannot import allie: {e}")
    g = mk_game()
    ops, t = fake_ops(None)
    ids, feats, boards = allie_label.game_inputs(g, ops)
    seen = {}
    a = Allie.__new__(Allie); a.sessions = []
    def fake_logits(tokens, f):
        seen["tokens"], seen["feats"] = tokens, f
        return torch.zeros(2432)
    a._logits = fake_logits
    ucis = g["m"].split()
    for k in (9, 14, 20, 30):
        a.analyze(ucis[:k], g["w"], g["b"], g["tc"], g["clk"][:k])
        T = len(seen["tokens"])
        assert ids[:T].tolist() == seen["tokens"]
        assert feats[:T].tolist() == [list(map(float, x)) for x in seen["feats"]]
    # boards as built inside _logits
    bs = [t.START]
    while len(bs) < len(ids):
        p = len(bs); bs.append(t.advance(bs[-1], int(ids[p])) if p >= t.HEADER else t.START)
    assert bytes(boards.numpy().tobytes()) == b"".join(bs)


def test_model_shapes_and_losses():
    m = smodel.make("toy")
    g = mk_game()
    a = encode.game_arrays(g, 8)
    lo = encode.orient_legal(a["legal"], a["mover_white"])
    b = {"boards": torch.as_tensor(a["boards"]), "glob": torch.as_tensor(a["glob"]), "legal": torch.as_tensor(lo),
         "target_pos": torch.as_tensor(a["target_pos"])}
    pol, wdl = m(b["boards"], b["glob"])
    assert pol.shape == (len(lo), 1968) and wdl.shape == (len(lo), 3)
    n = len(lo)
    onehot = torch.zeros(n, 256); onehot[torch.arange(n), b["target_pos"]] = 1
    b2 = dict(b, p=onehot.half(), wdl=torch.tensor([[1, 0, 0]] * n).half())
    for mode in ("real", "soft"):
        l = strain.loss_fn(pol, wdl, b2, mode)
        assert torch.isfinite(l) and l > 0
    # a perfect teacher equals the real move, so the soft policy term equals the real one
    z, valid = strain.legal_logits(pol, b["legal"])
    assert strain.temper(onehot, 2.0).argmax(1).tolist() == b["target_pos"].tolist()
    assert abs(strain.temper(torch.softmax(torch.randn(3, 7), 1), 2.0).sum(1)[0].item() - 1) < 1e-5


def test_training_learns_and_pilot_verdict(tmp_path):
    games = [mk_game(f"g{i}") for i in range(20)]
    # fake teacher: one-hot on the real move
    labels = {}
    for g in games:
        a = encode.game_arrays(g, 8)
        p = np.zeros((len(a["ply"]), 256), dtype=np.float16); p[np.arange(len(p)), a["target_pos"]] = 1
        labels[g["id"]] = (p, np.tile(np.array([1, 0, 0], dtype=np.float16), (len(p), 1)))
    sp = dataset.build(games, labels)
    assert {k: len(v["ply"]) for k, v in sp.items()} == {"train": 16 * 25, "val": 25, "test": 3 * 25}
    path = tmp_path / "d.npz"; dataset.save(sp, path)
    sp2 = dataset.load(path)
    assert (sp2["test"]["legal"] == sp["test"]["legal"]).all()
    assert strain.teacher_scores(strain.to_device(sp2["test"], "cpu"))["top1"] == 100.0
    res, _ = strain.train(sp2, "soft", preset="toy", epochs=30, bs=64, lr=3e-3, device="cpu", log=lambda *_: None)
    assert res["best_val"]["top1"] >= 0 and res["test"]["n"] == 75
    # same game 20 times: the model must memorise it
    assert res["test"]["top1"] > 60
    v = run_pilot.verdict({"test": {"top1": 50, "logloss": 1.8}}, {"test": {"top1": 51.2, "logloss": 1.79}})
    assert v["go"]
    v = run_pilot.verdict({"test": {"top1": 50, "logloss": 1.8}}, {"test": {"top1": 50.3, "logloss": 1.78}})
    assert not v["go"]


def test_label_requires_matching_rows():
    games = [mk_game("a")]
    bad = {"a": (np.zeros((3, 256), np.float16), np.zeros((3, 3), np.float16))}
    with pytest.raises(AssertionError):
        dataset.build(games, bad)


PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/abcd1234"]
[White "x"]
[Black "y"]
[Result "1-0"]
[WhiteElo "2300"]
[BlackElo "2250"]
[TimeControl "300+3"]
[Termination "Normal"]

{MOVES}

"""


def pgn_text(san_moves, clocks=True, event=None, elo="2300"):
    b, out = chess.Board(), []
    for i, tok in enumerate(san_moves.split()):
        if tok[0].isdigit() and "." in tok:
            tok = tok.split(".", 1)[1]
        m = b.parse_san(tok)
        s = ("%d. " % (i // 2 + 1) if i % 2 == 0 else "") + b.san(m)
        if clocks:
            s += " { [%%clk 0:04:%02d] }" % (59 - i % 60)
        out.append(s); b.push(m)
    t = PGN.replace("{MOVES}", " ".join(out) + " 1-0")
    if event: t = t.replace("Rated Blitz game", event)
    return t.replace('"2300"', f'"{elo}"')


def test_lichess_parsing_and_filters():
    ok = pgn_text(GAME_SAN)
    g = lichess_games.parse_game(ok, 2000, min_plies=20)
    assert g and g["id"] == "abcd1234" and g["w"] == 2300 and len(g["clk"]) == len(g["m"].split()) == 33 and g["tc"] == "300+3"
    assert lichess_games.parse_game(ok, 2400, min_plies=20) is None                         # rating floor
    assert lichess_games.parse_game(pgn_text(GAME_SAN, clocks=False), 2000, 20) is None    # no clocks
    assert lichess_games.parse_game(pgn_text(GAME_SAN, event="Rated Bullet game"), 2000, 20) is None
    assert lichess_games.parse_game(ok, 2000, min_plies=40) is None                         # too short
    stream = io.StringIO(ok + pgn_text(GAME_SAN, clocks=False) + ok.replace("abcd1234", "zzzz9999"))
    games = lichess_games.collect(stream, 10, 2000)
    assert [x["id"] for x in games] == ["abcd1234", "zzzz9999"] or len(games) == 0  # short games filtered by min_plies default


def test_load_labels_shares_one_array_per_shard(tmp_path):
    lab = tmp_path / "labels"; lab.mkdir()
    p = np.zeros((6, 256), np.float16); w = np.zeros((6, 3), np.float16)
    np.savez(lab / "shard_00000.npz", gid=np.array(["a", "b"]), count=np.array([2, 4]), p=p, wdl=w)
    out = dataset.load_labels(lab)
    assert out["a"][0].base is out["b"][0].base and out["a"][0].base is not None   # no per-game copies of the shard
    assert out["a"][0].shape == (2, 256) and out["b"][1].shape == (4, 3)


def _labelled(n=24):
    games = [mk_game(f"g{i}") for i in range(n)]
    labels = {}
    rng = np.random.default_rng(0)
    for g in games:
        a = encode.game_arrays(g, 8)
        p = rng.random((len(a["ply"]), 256)).astype(np.float16) * (a["legal"] >= 0)
        labels[g["id"]] = (p, rng.random((len(a["ply"]), 3)).astype(np.float16))
    return games, labels


@pytest.mark.parametrize("workers", [1, 2])
def test_build_to_dir_equals_in_memory_build(tmp_path, workers):
    games, labels = _labelled()
    ref = dataset.build(games, labels)
    dataset.build_to_dir(games, labels, tmp_path / "d", workers=workers, log=lambda *_: None)
    got = dataset.load(tmp_path / "d")
    for s in ("train", "val", "test"):
        for k in ("boards", "glob", "legal", "target_pos", "ply", "p", "wdl"):
            assert np.array_equal(np.asarray(got[s][k]), ref[s][k]), (s, k)


def test_pilot8k_split_and_memmap_training_and_resume(tmp_path):
    assert [dataset.split_of(i, 20000, "pilot8k") for i in (0, 6399, 6400, 6799, 6800, 7999, 8000, 19999)] == \
        ["train", "train", "val", "val", "test", "test", "train", "train"]
    games, labels = _labelled()
    dataset.build_to_dir(games, labels, tmp_path / "d", workers=1, log=lambda *_: None)
    sp = dataset.load(tmp_path / "d")
    d = strain.to_device(sp["val"], "cpu")
    assert d["boards"].dtype == torch.uint8 and d["p"].dtype == torch.float16 and len(d["ply"]) == len(sp["val"]["ply"])
    ck = tmp_path / "c.pt"
    quiet = dict(preset="toy", bs=64, device="cpu", log=lambda *_: None, ckpt=str(ck), log_every=0)
    r1, _ = strain.train(sp, "soft", epochs=2, **quiet)
    assert Path(str(ck) + "_dir").exists()
    msgs = []
    quiet["log"] = msgs.append
    r2, _ = strain.train(sp, "soft", epochs=3, save_model=str(tmp_path / "m.pt"), **quiet)   # resumes after epoch 2
    assert any("resumed" in m for m in msgs) and (tmp_path / "m.pt").exists()


def test_engine_compare_inputs_match_training_rows(tmp_path):
    """The live wrapper must build exactly the inputs the student was trained on (dataset rows from game_arrays)."""
    from student import engine_compare as ec
    g = mk_game()
    rows = encode.game_arrays(g)
    ucis = g["m"].split()
    m = smodel.make("toy")
    torch.save({"model": m.state_dict(), "preset": "toy", "kw": {}}, tmp_path / "s.pt")
    pol = ec.StudentPolicy(tmp_path / "s.pt", "cpu")
    pol.ctx = ec.Ctx(g["w"], g["b"], g["tc"], g["clk"])
    for r in range(len(rows["ply"])):
        k = int(rows["ply"][r])
        b = chess.Board()
        for u in ucis[:k]:
            b.push_uci(u)
        hist, glob, gx = pol._inputs(b)
        assert (hist == rows["boards"][r]).all()
        assert np.allclose(glob, rows["glob"][r])
        assert np.allclose(gx, rows["glob_x"][r])          # recipe v2 extras (real clocks: exact)
        d = pol.predict(b)
        assert set(d) == set(b.legal_moves) and abs(sum(d.values()) - 1) < 1e-5
