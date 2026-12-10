"""Never lose GPU time: save progress often, to a place that survives the Kaggle session, and resume from it.

Two pieces:
  Store      a local folder plus (optionally) a PRIVATE Hugging Face repository. save() writes atomically (temp file,
             then rename), keeps the newest `keep` checkpoints, and uploads in a background thread. latest() finds the
             newest checkpoint locally or, in a fresh session, downloads it from Hugging Face.
             put_file()/has_remote() do the same for labelling shards and dataset chunks.
  TimeGuard  says when to stop: a run ends itself (saved and uploaded) before Kaggle's session limit or a set budget.

Hugging Face: set HF_TOKEN (on Kaggle: Add-ons > Secrets > HF_TOKEN) and pass repo="<your-name>/friction-ckpt".
The repository is created private if it does not exist. Without a token everything still works, locally only.
"""
from __future__ import annotations

import os, re, shutil, threading, time
from pathlib import Path

CKPT_RE = re.compile(r"^ckpt_(\d{9})\.pt$")


class Store:
    def __init__(self, local_dir, repo=None, token=None, keep=2, prefix="", log=print):
        self.dir = Path(local_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep, self.prefix, self.log = keep, prefix.strip("/"), log
        self.token = token or os.environ.get("HF_TOKEN")
        self.repo = repo if (repo and self.token) else None
        if repo and not self.token:
            log(f"WARNING: no HF_TOKEN, checkpoints stay in {self.dir} only (lost if the Kaggle session dies)")
        self.api = None
        self._uploads: list[threading.Thread] = []
        self.upload_errors = 0
        if self.repo:
            from huggingface_hub import HfApi
            self.api = HfApi(token=self.token)
            self.api.create_repo(self.repo, private=True, exist_ok=True)

    # ---------------------------------------------------------------- remote helpers
    def _remote(self, name):
        return f"{self.prefix}/{name}" if self.prefix else name

    def _upload(self, path: Path, name: str, wait=False):
        if not self.api:
            return
        def run():
            for attempt in range(4):
                try:
                    self.api.upload_file(path_or_fileobj=str(path), path_in_repo=self._remote(name), repo_id=self.repo,
                                         commit_message=f"save {name}")
                    return
                except Exception as e:      # network blips: retry with backoff, never crash the run
                    self.log(f"  upload of {name} failed ({type(e).__name__}: {e}); retry {attempt + 1}/4")
                    time.sleep(5 * 2 ** attempt)
            self.upload_errors += 1
            self.log(f"  WARNING: {name} NOT uploaded; it is only in {self.dir}")
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self._uploads.append(t)
        if wait:
            t.join()

    def wait(self):
        """Block until every upload has finished (call before the run ends)."""
        for t in self._uploads:
            t.join()
        self._uploads = []

    def remote_names(self):
        if not self.api:
            return []
        files = self.api.list_repo_files(self.repo)
        p = self.prefix + "/" if self.prefix else ""
        return [f[len(p):] for f in files if f.startswith(p) and "/" not in f[len(p):]]

    # ---------------------------------------------------------------- training checkpoints
    def save(self, state: dict, step: int, wait=False):
        import torch
        name = f"ckpt_{step:09d}.pt"
        tmp = self.dir / (name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.dir / name)           # atomic: a crash mid-save never leaves a broken checkpoint
        olds = sorted(f for f in self.dir.iterdir() if CKPT_RE.match(f.name))[:-self.keep]
        for f in olds:
            f.unlink()
        self._upload(self.dir / name, name, wait=wait)
        if self.api:                                 # remove old remote checkpoints (keeps the repo small)
            def prune():
                try:
                    rem = sorted(n for n in self.remote_names() if CKPT_RE.match(n))
                    for n in rem[:-self.keep]:
                        if n != name:
                            self.api.delete_file(self._remote(n), self.repo, commit_message=f"prune {n}")
                except Exception as e:
                    self.log(f"  prune skipped ({type(e).__name__})")
            threading.Thread(target=prune, daemon=True).start()
        return self.dir / name

    def latest(self):
        """Path of the newest checkpoint: local if present, else downloaded from Hugging Face. None if there is none."""
        local = sorted(f for f in self.dir.iterdir() if CKPT_RE.match(f.name))
        best_local = int(CKPT_RE.match(local[-1].name).group(1)) if local else -1
        remote = sorted(n for n in self.remote_names() if CKPT_RE.match(n)) if self.api else []
        best_remote = int(CKPT_RE.match(remote[-1]).group(1)) if remote else -1
        if best_remote > best_local:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(self.repo, self._remote(remote[-1]), token=self.token)
            dst = self.dir / remote[-1]
            shutil.copy(p, dst)
            self.log(f"downloaded {remote[-1]} from Hugging Face")
            return dst
        return local[-1] if local else None

    # ---------------------------------------------------------------- shards / chunks (labelling, dataset build)
    def put_file(self, path, wait=False):
        """Upload a finished file (e.g. labels/shard_00012.npz) under its own name."""
        path = Path(path)
        self._upload(path, path.name, wait=wait)

    def has(self, name, remote_cache=None):
        """True if `name` exists locally (in self.dir) or remotely."""
        if (self.dir / name).exists():
            return True
        names = remote_cache if remote_cache is not None else set(self.remote_names())
        return name in names

    def fetch(self, name):
        """Download `name` into self.dir if it is only remote. Returns the local path."""
        dst = self.dir / name
        if not dst.exists() and self.api:
            from huggingface_hub import hf_hub_download
            shutil.copy(hf_hub_download(self.repo, self._remote(name), token=self.token), dst)
        return dst


def _fetch_to(self, name, dst):
    """Download `name` straight to the path `dst` (no second copy in the HF cache: for big files)."""
    from huggingface_hub import hf_hub_download
    dst = Path(dst)
    p = hf_hub_download(self.repo, self._remote(name), token=self.token, local_dir=str(dst.parent / "_hf"))
    os.replace(p, dst)
    return dst


Store.fetch_to = _fetch_to


class TimeGuard:
    """stop() is True once `hours` have passed since start (default 7 h: well inside Kaggle's GPU session limit)."""

    def __init__(self, hours=7.0, start=None):
        self.hours, self.t0 = hours, start or time.time()

    def elapsed_h(self):
        return (time.time() - self.t0) / 3600

    def stop(self):
        return self.hours is not None and self.elapsed_h() >= self.hours


def rng_state():
    import random
    import numpy as np
    import torch
    s = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    import random
    import numpy as np
    import torch
    # A checkpoint loaded with map_location="cuda" moves these ByteTensors to the GPU, but torch wants them as CPU
    # ByteTensors: bring them back first (the Kaggle drill failed here with "RNG state must be a torch.ByteTensor").
    cpu_bytes = lambda t: torch.as_tensor(t).detach().to("cpu", torch.uint8)
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(cpu_bytes(s["torch"]))
    if "cuda" in s and torch.cuda.is_available():
        st = [cpu_bytes(t) for t in s["cuda"]]
        if len(st) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(st)
        else:                                          # saved on a machine with another GPU count
            torch.cuda.set_rng_state(st[0])
