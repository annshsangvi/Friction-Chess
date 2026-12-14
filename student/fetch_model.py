"""Download the shipped student model (s6v2 from the big run) from your private Hugging Face repo to models/.

    python -m student.fetch_model            # needs HF_TOKEN (asks if not set); repo = <your HF name>/friction-ckpt
"""
from __future__ import annotations

import argparse, getpass, os, shutil
from pathlib import Path

from .policy import DEFAULT_MODEL

REMOTE = "train_big_s6v2/student_big_s6v2.pt"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--remote", default=REMOTE)
    ap.add_argument("--out", default=str(DEFAULT_MODEL))
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ.get("HF_TOKEN") or getpass.getpass("Hugging Face token (not shown): ").strip()
    repo = HfApi(token=token).whoami()["name"] + "/friction-ckpt"
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(repo, a.remote, token=token)
    shutil.copy(p, out)
    print(f"saved {repo}/{a.remote} -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
