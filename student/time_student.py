"""Speed of an (untrained) student: ms per position, one at a time and batched. Training is not needed to time it.

  python -m student.time_student                # picks mps (Mac GPU), cuda, or cpu
  python -m student.time_student --device cpu
"""
import argparse, json, statistics, time

import torch

from .encode import GLOB
from .model import make, n_params


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()
    elif dev == "mps": torch.mps.synchronize()


def bench(preset, dev, batch, reps):
    m = make(preset).to(dev).eval()
    b = torch.randint(0, 13, (batch, 8, 64), dtype=torch.uint8, device=dev)
    g = torch.zeros(batch, GLOB, device=dev)
    with torch.no_grad():
        for _ in range(5): m(b, g)
        sync(dev); ts = []
        for _ in range(reps):
            t = time.perf_counter(); m(b, g); sync(dev); ts.append(time.perf_counter() - t)
    return round(1000 * statistics.median(ts) / batch, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = {"device": a.device}
    for preset in ("s6", "m23"):
        out[preset] = {"params_m": round(n_params(make(preset)) / 1e6, 1),
                       "ms_per_position_single": bench(preset, a.device, 1, 50),
                       "ms_per_position_batch64": bench(preset, a.device, 64, 20)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
