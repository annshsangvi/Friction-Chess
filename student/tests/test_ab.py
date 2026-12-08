"""Recipe v2 (model, data fields, training switches) and the Run A / Run B runner, end to end on CPU with fake labels."""
import json, sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from student import encode, dataset, run_ab, model as smodel, train as strain


def random_game(gid, rng, plies=40, base=180, inc=2):
    b, ucis, clk, left = chess.Board(), [], [], [base, base]
    for k in range(plies):
        moves = list(b.legal_moves)
        if not moves:
            break
        m = moves[rng.integers(len(moves))]
        ucis.append(m.uci()); b.push(m)
        side = k % 2
        if k >= 2:                                   # a side's first move does not tick (as on Lichess)
            left[side] = max(0, left[side] - int(rng.integers(0, 20)) + inc)
        clk.append(left[side])
    return {"id": gid, "m": " ".join(ucis), "w": int(rng.integers(1900, 2600)), "b": int(rng.integers(1900, 2600)),
            "tc": f"{base}+{inc}", "clk": clk, "res": "1/2-1/2"}


def test_think_bins_match_allie_formula():
    import math
    for s in [0, 3, 15, 16, 17, 30, 60, 300, 3600, 100000]:
        allie = (1 + s if s < 16 else min(63, 17 + round(7.06 * math.log(max(s, 16) / 16)))) - 1
        assert encode.think_bin(s) == allie


def test_think_features_from_clocks():
    g = random_game("x", np.random.default_rng(0))
    clocks, base, inc = g["clk"], 180, 2
    a = encode.game_arrays(g, ply_min=0)
    k = 10
    spent = clocks[k - 2] - clocks[k] + inc
    assert a["tt"][k] == encode.think_bin(spent)
    prev = clocks[k - 4] - clocks[k - 2] + inc
    assert a["glob_x"][k][1] == 1.0 and abs(a["glob_x"][k][0] - np.log1p(prev) / 8) < 1e-6
    assert a["glob_x"][3][1] == 0.0 and a["tt"][1] == -1          # too early in the game: unknown
    g2 = dict(g, clk=None, tc="-")
    a2 = encode.game_arrays(g2, ply_min=0)
    assert (a2["tt"] == -1).all() and (a2["glob_x"] == 0).all()


def test_v2_history_fill_and_clock_drop():
    m = smodel.make("toyv2")
    b = torch.zeros(2, 8, 64, dtype=torch.uint8)
    b[:, 0, 0], b[:, 1, 1], b[:, 2, 2] = 1, 2, 3                   # 3 real boards, 5 empty slots
    f = m.fill_history(b)
    assert (f[:, 3:] == b[:, 2:3]).all() and (f[:, :3] == b[:, :3]).all()
    m.eval()
    g = torch.randn(4, encode.GLOB); g[:, 4] = 1
    _, feats = m.clock_features(g, torch.ones(4, 2))
    assert feats.abs().sum() > 0
    m.train(); m.clock_drop = 1.0
    g2, feats = m.clock_features(g, torch.ones(4, 2))
    assert feats.abs().sum() == 0 and (g2[:, 4:7] == 0).all() and (g2[:, :4] == g[:, :4]).all()


def test_board_bias_changes_attention():
    torch.manual_seed(0)
    m = smodel.make("toyv2").eval()
    blk = m.blocks[0]
    x = torch.randn(2, 65, 64)
    for p in blk.bias.parameters():
        torch.nn.init.normal_(p, std=0.5)
    with torch.no_grad():
        m.shared.normal_(std=1.0)
        torch.nn.init.normal_(blk.proj.weight, std=0.1)
        y1 = blk(x, m.shared)
        y0 = blk(x, torch.zeros_like(m.shared))
    assert not torch.allclose(y1, y0)


def test_muon_orthogonalizes_and_learns():
    g = torch.randn(64, 32)
    o = strain.orthogonalize(g)
    s = torch.linalg.svdvals(o)
    assert 0.5 < s.min() and s.max() < 1.3                         # singular values pushed towards 1
    m = smodel.make("toyv2")
    opts = strain.make_optimizers(m, 1e-3, "muon")
    names = {id(p) for p in opts[0].param_groups[0]["params"]}
    assert all(id(blk.qkv.weight) in names and id(blk.down.weight) in names for blk in m.blocks)
    assert id(m.sq_in.weight) not in names and id(m.shared) not in names


def test_run_ab_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    games = [random_game(f"g{i}", rng) for i in range(12)]
    work = tmp_path / "work"
    (work / "labels").mkdir(parents=True)
    (work / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    P, W, gid, cnt = [], [], [], []                                  # fake Allie labels, aligned like the real ones
    for g in games:
        a = encode.game_arrays(g)
        n = len(a["ply"])
        p = np.zeros((n, encode.MAXL), np.float16)
        for r in range(n):
            q = rng.random(a["nlegal"][r]); p[r, : len(q)] = q / q.sum()
        P.append(p); W.append(np.full((n, 3), 1 / 3, np.float16)); gid.append(g["id"]); cnt.append(n)
    np.savez(work / "labels" / "shard_00000.npz", gid=np.array(gid), count=np.array(cnt), p=np.concatenate(P),
             wdl=np.concatenate(W))
    monkeypatch.setattr(run_ab, "VARIANTS", {"A": dict(preset="toyv2", opt="muon", schedule="linear", ema=True),
                                             "B": dict(preset="toyv2", gab_dim=0, opt="muon", schedule="linear", ema=True)})
    rc = run_ab.main(["--work", str(work), "--device", "cpu", "--epochs", "2", "--bs", "16", "--split", "frac",
                      "--workers", "1", "--inputs", str(tmp_path / "none")])
    assert rc == 0
    text = (work / "RESULTS_AB.txt").read_text()
    assert "Run A" in text and "Run B" in text and "Run A vs scale test" in text and "attention bias" in text
    assert "Think-time head" in text
    r = json.loads((work / "ab_meta" / "result_A.json").read_text())
    assert "think_top1" in r["test"] and r["speed_ms_per_position_batch512"] > 0
    # a second run finds both results and only re-writes the summary; it re-scores the scale test's model if given
    inp = tmp_path / "scale_output"; inp.mkdir()
    torch.save({"model": smodel.make("toy").state_dict(), "preset": "toy", "kw": {}}, inp / "student_scale.pt")
    assert run_ab.main(["--work", str(work), "--device", "cpu", "--split", "frac", "--workers", "1",
                        "--inputs", str(inp)]) == 0
    text = (work / "RESULTS_AB.txt").read_text()
    assert "re-scored from" in text and "log-loss" in text.split("Run A vs scale test")[1].split("\n")[0]
    import subprocess
    r = subprocess.run([sys.executable, "-m", "student.run_ab", "--work", str(work), "--device", "cpu", "--split", "frac",
                        "--workers", "1", "--deadline", "9999999999"], cwd=ROOT, timeout=300, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]              # the command-line run ends by itself (hard exit)
    text = (work / "RESULTS_AB.txt").read_text()
    assert "Run A vs scale test" in text and "log-loss" in text.split("Run A vs scale test")[1].split("\n")[0]
