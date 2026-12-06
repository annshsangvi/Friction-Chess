"""Human-move predictors behind one interface, for the benchmark only.

Every predictor implements
    game_dists(game, plies) -> list[dict[str, float]]
game is one test-set record ({"w","b","m","clk","tc"}), plies are 0-based ply indices; entry i is
{legal move (UCI): probability} for the position BEFORE move number plies[i] was played.

  maia2          plain Maia-2 (MIT), --maia-type rapid|blitz
  elite          Maia-2 with our elite_base.pt weights (same code path, --checkpoint)
  maia3-5m/23m/79m   Maia-3 (AGPL-3.0). EVALUATION ONLY: installed with pip into the benchmark
                 environment, never copied into this repo or shipped. Gets the real 8-board history.
  allie-2.1 / allie-2.0   Allie (MIT). Reads the whole game so far, both ratings, the time control
                 and the clocks when the PGN has them (--allie-no-clock to hide them).

Ratings: the test set holds FIDE ratings. Maia-2 puts every rating >= 2000 in one bucket, so the
scale does not matter for it. Maia-3 and Allie take the number as is; Allie trained on OTB games with
FIDE ratings too, Maia-3 only on Lichess blitz ratings (FIDE 2600 is not Lichess 2600).
"""
from __future__ import annotations

import time
from collections import deque

import chess


def _norm(d: dict[str, float]) -> dict[str, float]:
    s = sum(d.values())
    return {k: v / s for k, v in d.items()} if s > 0 else {k: 1 / len(d) for k in d}


def pick_device(want: str = "auto") -> str:
    import torch
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str):
    import torch
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# ------------------------------------------------------------------ Maia-2 (plain and elite_base)
class Maia2Predictor:
    def __init__(self, maia_type="rapid", checkpoint=None, device="auto", save_root="./maia2_models",
                 batch_size=256, net=None):
        import torch
        from maia2 import inference, model as maia_model
        self.torch = torch
        self.device = pick_device(device)
        if net is None:
            net = maia_model.from_pretrained(type=maia_type, device="cpu", save_root=save_root)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            net.load_state_dict(state.get("model_state_dict", state))
        self.net = net.to(self.device).eval()
        self.moves_d, self.elo_d, self.idx_to_move = inference.prepare()
        self.pre = inference.preprocessing
        self.bs = batch_size

    def boards_dists(self, items):
        """items: list of (board, my_elo, opp_elo) -> list of dists. Used by game_dists and speed tests."""
        from maia2.utils import mirror_move
        torch = self.torch
        out = []
        for s in range(0, len(items), self.bs):
            chunk = items[s:s + self.bs]
            xs, es, eo, ls = [], [], [], []
            for b, me, opp in chunk:
                x, e1, e2, legal = self.pre(b.fen(), me, opp, self.elo_d, self.moves_d)
                xs.append(x); es.append(e1); eo.append(e2); ls.append(legal)
            with torch.no_grad():
                logits, _, _ = self.net(torch.stack(xs).to(self.device), torch.tensor(es).to(self.device),
                                        torch.tensor(eo).to(self.device))
                legal_t = torch.stack(ls).to(self.device).bool()
                probs = logits.float().masked_fill(~legal_t, float("-inf")).softmax(-1).cpu()
            legal_c = legal_t.cpu()
            for i, (b, _, _) in enumerate(chunk):
                d = {}
                for idx in legal_c[i].nonzero().flatten().tolist():
                    u = self.idx_to_move[idx]
                    d[mirror_move(u) if b.turn == chess.BLACK else u] = float(probs[i, idx])
                legal = {m.uci() for m in b.legal_moves}
                out.append(_norm({k: v for k, v in d.items() if k in legal}))
        return out

    def game_dists(self, game, plies):
        want, items, board = set(plies), [], chess.Board()
        for ply, u in enumerate(game["m"].split()):
            if ply in want:
                white = board.turn == chess.WHITE
                me, opp = (game["w"], game["b"]) if white else (game["b"], game["w"])
                items.append((board.copy(stack=False), me, opp))
            board.push_uci(u)
        return self.boards_dists(items)


# ------------------------------------------------------------------ Maia-3 (AGPL, benchmark only)
class Maia3Predictor:
    def __init__(self, size="79m", device="auto", batch_size=256):
        import torch
        from maia3 import uci as m3
        from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
        self.torch = torch
        self.device = pick_device(device)
        cfg = m3.parse_args(["--model", size, "--device", self.device, "--use-uci-history", "--no-use-amp"])
        eng = m3.Maia3UCIEngine(cfg)
        eng.ensure_model_loaded()
        self.cfg, self.model = cfg, eng.model
        self.all_moves_dict, self.idx_to_move = eng.all_moves_dict, eng.idx_to_move
        self.ght, self.glm, self.tok = get_historical_tokens, get_legal_moves_mask, tokenize_board
        self.bs = batch_size

    def _run(self, items):
        """items: list of (board, history deque of tokens, my_elo, opp_elo)."""
        from maia3.utils import mirror_move
        torch = self.torch
        out = []
        for s in range(0, len(items), self.bs):
            chunk = items[s:s + self.bs]
            toks = torch.stack([self.ght(h, self.cfg, base=0.0, inc=0.0, clk_left_before=0.0, clk_ponder=0.0)
                                for _, h, _, _ in chunk]).to(self.device)
            se = torch.tensor([c[2] for c in chunk], dtype=torch.long, device=self.device)
            oe = torch.tensor([c[3] for c in chunk], dtype=torch.long, device=self.device)
            masks = torch.stack([self.glm(b, self.all_moves_dict) for b, _, _, _ in chunk]).to(self.device)
            with torch.no_grad():
                logits, _, _ = self.model(toks, se, oe)
                probs = logits.float().masked_fill(~masks, float("-inf")).softmax(-1).cpu()
            masks = masks.cpu()
            for i, (b, _, _, _) in enumerate(chunk):
                d = {}
                for idx in masks[i].nonzero().flatten().tolist():
                    u = self.idx_to_move[idx]
                    d[mirror_move(u) if b.turn == chess.BLACK else u] = float(probs[i, idx])
                out.append(_norm(d))
        return out

    def game_dists(self, game, plies):
        want, items, board = set(plies), [], chess.Board()
        hist = deque([self.tok(board)], maxlen=self.cfg.history)
        for ply, u in enumerate(game["m"].split()):
            if ply in want:
                white = board.turn == chess.WHITE
                me, opp = (game["w"], game["b"]) if white else (game["b"], game["w"])
                items.append((board.copy(stack=False), deque(hist, maxlen=self.cfg.history), me, opp))
            board.push_uci(u)
            hist.append(self.tok(board))
        return self._run(items)

    def boards_dists(self, items):
        """Speed tests: (board, my_elo, opp_elo) with the board's own move stack as history."""
        packed = []
        for b, me, opp in items:
            replay, hist = chess.Board(), None
            hist = deque([self.tok(replay)], maxlen=self.cfg.history)
            for mv in b.move_stack:
                replay.push(mv); hist.append(self.tok(replay))
            packed.append((b, hist, me, opp))
        return self._run(packed)


# ------------------------------------------------------------------ Allie (MIT)
class AlliePredictor:
    def __init__(self, repo="yimingzhang/allie-2.1", device="auto", int8=None, use_clock=True, threads=None):
        import torch
        dev = pick_device(device)
        if dev == "mps":
            dev = "cpu"   # Allie supports CUDA and CPU only; on a Mac it runs on the CPU (int8)
        self.device = dev
        kw = {"device": dev}
        if int8 is not None:
            kw["int8"] = int8
        if threads:
            kw["threads"] = threads
        try:   # the allie package if installed (pip install git+https://github.com/y0mingzhang/allie)
            from allie.lichess.api import Allie
            self.m = Allie.from_pretrained(repo, **kw)
        except ImportError:   # otherwise the same code from the Hugging Face repo
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained(repo, trust_remote_code=True, **kw)
        self.use_clock = use_clock
        self.torch = torch

    def game_dists(self, game, plies):
        moves = game["m"].split()
        clk = game.get("clk") if self.use_clock else None
        out = []
        for ply in sorted(plies):   # in order, so each call extends the cached game by one token
            c = list(clk[:ply]) if clk else [None] * ply
            out.append(dict(self.m.predict(moves[:ply], white_elo=game["w"], black_elo=game["b"],
                                           time_control=game.get("tc"), clocks=c)))
        order = {p: i for i, p in enumerate(sorted(plies))}
        return [out[order[p]] for p in plies]

    def boards_dists(self, items):
        out = []
        for b, me, opp in items:
            w, bl = (me, opp) if b.turn == chess.WHITE else (opp, me)
            mv = [m.uci() for m in b.move_stack]
            out.append(dict(self.m.predict(mv, white_elo=w, black_elo=bl, time_control=None,
                                           clocks=[None] * len(mv))))
        return out


# ------------------------------------------------------------------ factory
def make(name: str, a) -> object:
    if name == "maia2":
        return Maia2Predictor(a.maia_type, None, a.device, a.maia_dir)
    if name == "elite":
        if not a.elite_checkpoint:
            raise SystemExit("--elite-checkpoint path/to/elite_base.pt is needed for 'elite'")
        return Maia2Predictor(a.maia_type, a.elite_checkpoint, a.device, a.maia_dir)
    if name.startswith("maia3-"):
        return Maia3Predictor(name.split("-", 1)[1], a.device)
    if name in ("allie-2.1", "allie-2.0"):
        return AlliePredictor(f"yimingzhang/{name}", a.device, None if not a.allie_bf16 else False,
                              not a.allie_no_clock, a.allie_threads)
    raise SystemExit(f"unknown model {name}")


MODELS = ["maia2", "elite", "maia3-5m", "maia3-23m", "maia3-79m", "allie-2.0", "allie-2.1"]


def peak_memory_mb(device: str) -> dict:
    import resource, sys, torch
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 1e6 if sys.platform == "darwin" else rss / 1e3   # bytes on macOS, KB on Linux
    out = {"peak_rss_mb": round(rss_mb)}
    if device.startswith("cuda"):
        out["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6)
    if device == "mps":
        out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1e6)
    return out


def timed(fn, device):
    sync(device); t = time.perf_counter(); r = fn(); sync(device)
    return r, time.perf_counter() - t
