"""Big run: game selection, compact data (must equal the old format), streaming training, two-worker runner."""
import io, time, json, sys
from pathlib import Path

import chess, chess.pgn
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from student import bigdata, encode, dataset, train as strain
from student.tests.test_ab import random_game


def fake_labels(games, k=bigdata.TOPK, ply_min=8, seed=0):
    """Random teacher distributions over each position's legal moves, in both formats (full 256 and top-k)."""
    rng = np.random.default_rng(seed)
    full, top = {}, {}
    for g in games:
        a = encode.game_arrays(g, ply_min)
        n = len(a["ply"])
        p = rng.random((n, 256)) ** 4 * (a["legal"] >= 0)
        p = (p / p.sum(1, keepdims=True)).astype(np.float16)
        w = np.tile(np.array([0.5, 0.3, 0.2], dtype=np.float16), (n, 1))
        full[g["id"]] = (p, w)
        idx, pr = bigdata.topk_from_legal(p, a["legal"], k)
        top[g["id"]] = (idx, pr, w)
    return full, top


def write_chunk(tmp, name, games, top):
    gf = tmp / f"{name}.jsonl"
    gf.write_text("".join(json.dumps(g) + "\n" for g in games))
    lf = tmp / f"{name}.npz"
    np.savez(lf, gid=np.array([g["id"] for g in games]), count=np.array([len(top[g["id"]][0]) for g in games]),
             top_idx=np.concatenate([top[g["id"]][0] for g in games]), top_p=np.concatenate([top[g["id"]][1] for g in games]),
             wdl=np.concatenate([top[g["id"]][2] for g in games]))
    return gf, lf


def test_compact_batches_equal_old_format(tmp_path):
    rng = np.random.default_rng(1)
    games = [random_game(f"g{i}", rng, plies=int(rng.integers(20, 60))) for i in range(12)]
    games[3]["src"] = "otb"
    full, top = fake_labels(games, k=256)               # k=256: nothing outside the top-k, must match exactly
    pairs = [write_chunk(tmp_path, "c0", games[:6], top), write_chunk(tmp_path, "c1", games[6:], top)]
    counts = bigdata.build(pairs, {"train": tmp_path / "tr"}, workers=1, val=False, log=lambda *_: None)
    ref = dataset.build(games, full)
    old = {k: np.concatenate([ref[s][k] for s in ("train", "val", "test")]) for k in ref["train"] if k != "gid"}
    # dataset.build splits 80/5/15 in order; concatenated back it is the same order as ours
    d = bigdata.BigData(tmp_path / "tr")
    assert len(d) == counts["train"] == len(old["ply"])
    b = d.fetch(np.arange(len(d)))
    assert (b["boards"] == old["boards"]).all()
    assert np.allclose(b["glob"], old["glob"], atol=2e-3) and np.allclose(b["glob_x"], old["glob_x"], atol=2e-3)
    assert (b["tt"] == old["tt"]).all() and (b["ply"] == old["ply"]).all()
    for r in range(len(d)):
        L = b["legal"][r][b["legal"][r] >= 0]
        Lo = old["legal"][r][old["legal"][r] >= 0]
        assert set(L.tolist()) == set(Lo.tolist())
        assert L[b["target_pos"][r]] == Lo[old["target_pos"][r]]
        po = dict(zip(Lo.tolist(), old["p"][r][: len(Lo)].astype(float)))
        for j, mv in enumerate(L.tolist()):
            assert abs(float(b["p"][r][j]) - po[mv]) < 2e-3
    otb_rows = b["glob_x"][:, 2] == 1
    assert otb_rows.sum() == len(games[3]["m"].split()) - 8


def test_topk_leftover_is_spread():
    p = np.zeros((1, 256), dtype=np.float32); legal = np.full((1, 256), -1)
    legal[0, :40] = np.arange(40) * 3
    p[0, :40] = 1 / 40
    idx, pr = bigdata.topk_from_legal(p, legal, 32)
    assert (idx >= 0).sum() == 32 and abs(pr.astype(float).sum() - 0.8) < 1e-3


def test_streaming_training_and_resume(tmp_path):
    from student.checkpoint import Store
    rng = np.random.default_rng(2)
    games = [random_game(f"s{i}", rng, plies=40) for i in range(30)]
    _, top = fake_labels(games)
    pairs = [write_chunk(tmp_path, "c", games, top)]
    bigdata.build(pairs, {"train": tmp_path / "tr", "val": tmp_path / "va"}, workers=1, log=lambda *_: None)
    if not (tmp_path / "va" / "ply.npy").exists() or len(bigdata.BigData(tmp_path / "va")) == 0:
        bigdata.build(pairs, {"train": tmp_path / "va"}, workers=1, val=False, log=lambda *_: None)
    sp = {"train": bigdata.BigData(tmp_path / "tr"), "val": bigdata.BigData(tmp_path / "va"),
          "test": bigdata.BigData(tmp_path / "va")}
    st = Store(tmp_path / "ck", log=lambda *_: None)
    q = dict(preset="toyv2", epochs=2, bs=64, device="cpu", log=lambda *_: None, log_every=0, store=st,
             opt="muon", schedule="linear", ema=True, src=True)
    r, m = strain.train(sp, "soft", **q)
    assert not r["stopped"] and r["test"]["n"] == len(sp["test"]) and 0 <= r["test"]["top1"] <= 100
    t = bigdata.teacher_scores(sp["test"])
    assert t["n"] == len(sp["test"])


# ------------------------------------------------------------------ selection + the whole runner on CPU
def synth_pgn(n=600, seed=0, otb=False):
    """Lichess-style (or broadcast-style) PGN text with clocks, ratings across bands, dates across September."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        g = chess.pgn.Game()
        speed = ["Bullet", "Blitz", "Rapid", "UltraBullet"][i % 4] if not otb else "Classical"
        avg = int(rng.integers(800, 2900)) if not otb else int(rng.integers(2250, 2800))
        day, hour = 1 + (i * 29) // n, int(rng.integers(0, 24))
        g.headers.update({"Event": f"Rated {speed} game", "Site": f"https://lichess.org/g{seed}x{i:05d}",
                          "WhiteElo": str(avg + 20), "BlackElo": str(avg - 20), "TimeControl": "60+0" if not otb else "5400+30",
                          "Termination": ["Normal", "Time forfeit", "Abandoned"][i % 3] if not otb else "Normal",
                          "UTCDate": f"2026.09.{day:02d}", "UTCTime": f"{hour:02d}:00:00", "Result": "1-0"})
        b, node, left = chess.Board(), g, [60, 60]
        for k in range(int(rng.integers(18, 50))):
            moves = list(b.legal_moves)
            if not moves:
                break
            m = moves[rng.integers(len(moves))]
            node = node.add_variation(m); b.push(m)
            left[k % 2] = max(1, left[k % 2] - int(rng.integers(0, 3)))
            if not otb:
                node.set_clock(left[k % 2])
        out.append(str(g))
    return "\n\n".join(out) + "\n"


def test_selection_filters_and_spread(tmp_path):
    from student import select_games as sg
    txt = synth_pgn(900)
    kept = {"train": [], "test": []}
    summ = sg.select_lichess(io.StringIO(txt), train_quota=40, test_quota=10,
                             sink=lambda k, g: kept[k].append(g), log=lambda *_: None)
    allg = kept["train"] + kept["test"]
    assert allg and all(g["src"] == "lichess" for g in allg)
    ids = {int(g["id"].split("x")[1]) for g in allg}
    assert all(i % 4 != 3 for i in ids)                         # UltraBullet never
    assert all(i % 3 != 2 for i in ids)                         # Abandoned never
    assert any(i % 4 == 0 for i in ids) and any(i % 3 == 1 for i in ids)   # bullet and time losses kept
    assert all(int(g["date"][-2:]) >= 28 for g in kept["test"]) and all(int(g["date"][-2:]) < 28 for g in kept["train"])
    assert max(summ["train_per_band"]) <= 40
    # spread: a band's games come from many different days, not just the first ones
    days = {int(g["date"][-2:]) for g in kept["train"] if g["band"] == 4}
    assert len(days) >= 5


def test_otb_pick_dedupes_and_prefers_top():
    from student import select_games as sg
    txt = synth_pgn(80, seed=3, otb=True)
    c = sg.otb_candidates(io.StringIO(txt + txt))                # every game twice (relayed twice)
    assert c and all(g["src"] == "otb" and g["clk"] is None for g in c)
    ch = sg.pick_otb(c, 30)
    assert len(ch) == 30 and len({g["m"] for g in ch}) == 30
    top = sum((g["w"] + g["b"]) / 2 >= 2500 for g in ch)
    assert top == min(30, sum((g["w"] + g["b"]) / 2 >= 2500 for g in sg.pick_otb(c, 10_000)))


def test_run_big_end_to_end_two_workers(tmp_path):
    """Selection + 2 labelling workers + build + 2 models side by side (CPU, fake teacher), then a rerun that
    must skip everything already done."""
    import subprocess
    pgn = tmp_path / "month.pgn"; pgn.write_text(synth_pgn(1500, seed=5))
    cmd = [sys.executable, "-m", "student.run_big", "--work", str(tmp_path / "w"), "--scratch", str(tmp_path / "s"),
           "--gpus", "2", "--lichess-file", str(pgn), "--skip-otb", "--fake-labels", "--train-positions", "20000",
           "--presets", "toyv2,toyv2b", "--epochs", "1", "--bs", "64", "--log-every", "0", "--workers", "1",
           "--chunk", "100"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1200)
    res = (tmp_path / "w" / "RESULTS_BIG.txt").read_text()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:] + res
    assert "FINISHED" in res and "toyv2 " in res and "toyv2b" in res and "test_sep" in res
    logs = {p.name: p.read_text() for p in (tmp_path / "w").glob("label_gpu*.log")}
    assert len(logs) == 2 and all("positions" in t for t in logs.values())      # both workers labelled files
    r2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r2.returncode == 0 and "already done" in r2.stdout and "finished earlier" in r2.stdout


# ------------------------------------------------------------------ fast selection (parallel download + scan)
def test_fast_selection_equals_slow(tmp_path):
    """The fast path must keep exactly the games the old path keeps (files saved by the first run stay valid),
    also when games are out of time order and blocks cut through the file at odd places."""
    import random
    from student import select_games as sg
    games = list(sg.iter_game_texts(io.StringIO(synth_pgn(1200, seed=7))))
    random.Random(2).shuffle(games)
    txt = "".join(g.rstrip("\n") + "\n\n" for g in games)
    p = tmp_path / "m.pgn"; p.write_text(txt)
    for tq, teq, blk in [(30, 8, 1 << 13), (400, 60, 1 << 16)]:
        A, B = [], []
        sa = sg.select_lichess(io.StringIO(txt), tq, teq, sink=lambda k, g: A.append((k, g)), log=lambda *_: None)
        sb = sg.select_lichess_fast(sg.cut_blocks(sg.file_pieces(p, 1 << 11), blk), tq, teq,
                                    sink=lambda k, g: B.append((k, g)), log=lambda *_: None, workers=2)
        assert A and A == B and sa["train_per_band"] == sb["train_per_band"]


def test_cached_download_polite_resumes_and_continues(tmp_path):
    """One connection; HTTP 429 with Retry-After is waited out; a connection cut mid-part is resumed; parts are
    saved to the cache; a second 'session' stopped by its deadline is continued by a third that reads the
    cached parts back and downloads only the rest. Output must be the exact file."""
    import http.server, threading, shutil, zstandard
    from student import select_games as sg
    raw = synth_pgn(400, seed=9).encode()
    comp = zstandard.ZstdCompressor().compress(raw)
    state = {"n": 0, "live": 0, "max_live": 0, "ranges": []}
    lock = threading.Lock()

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a):
            pass

        def do_GET(self):
            with lock:
                state["n"] += 1; state["live"] += 1; state["max_live"] = max(state["max_live"], state["live"])
                n = state["n"]
            try:
                if n % 4 == 2:                                   # every 4th request: rate limited
                    self.send_response(429); self.send_header("Retry-After", "1")
                    self.send_header("Content-Length", "0"); self.end_headers(); return
                a, b = self.headers["Range"].split("=")[1].split("-")
                a, b = int(a), (int(b) if b else len(comp) - 1)
                body = comp[a:b + 1]
                state["ranges"].append((a, b))
                self.send_response(206); self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(comp)}"); self.end_headers()
                if n % 5 == 3 and len(body) > 100:              # cut the connection halfway
                    self.wfile.write(body[:len(body) // 2]); self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(body)
            finally:
                with lock:
                    state["live"] -= 1

    class FakeCache:
        def __init__(self, d):
            self.dir = Path(d); self.dir.mkdir(); self.api = True
        def remote_names(self):
            return [f.name for f in self.dir.iterdir()]
        def put_file(self, p, wait=False):
            if Path(p).parent != self.dir:
                shutil.copy(p, self.dir / Path(p).name)
        def fetch(self, name):
            return self.dir / name
        def fetch_to(self, name, dst):
            shutil.copy(self.dir / name, dst); return dst

    from pathlib import Path
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/m.pgn.zst"
    cache = FakeCache(tmp_path / "cache")
    try:
        # session A: stops by deadline after some parts
        dl = sg.CachedDownload(url, tmp_path / "a", cache=cache, part_bytes=2048, log=lambda *_: None,
                               deadline=time.time() + 4, min_wait=0.2)
        got = b""
        try:
            while True:
                b = dl.read(1000)
                if not b:
                    break
                got += b
                time.sleep(0.05)
        except sg.Deadline:
            pass
        dl.close()
        saved = len([n for n in cache.remote_names() if n.startswith("part_")])
        assert 0 < saved
        n_before = state["n"]
        # session B: reads cached parts back, downloads only the rest
        dl = sg.CachedDownload(url, tmp_path / "b", cache=cache, part_bytes=2048, log=lambda *_: None, min_wait=0.2)
        out = b"".join(sg.zst_pieces(dl, 5000))
        assert out == raw
        n_parts = (len(comp) + 2047) // 2048
        assert len([n for n in cache.remote_names() if n.startswith("part_")]) == n_parts
        assert state["max_live"] == 1                            # never more than one connection
        assert state["n"] - n_before < 3 * (n_parts - saved) + 3    # did not re-download the saved parts
    finally:
        srv.shutdown()
