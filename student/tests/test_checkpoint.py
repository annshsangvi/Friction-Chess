"""Save-and-resume: the Store against a fake Hugging Face, the time guard, and the full resume drill on CPU."""
import subprocess, sys, time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from student import checkpoint


class FakeHub:
    """In-memory stand-in for huggingface_hub (upload, list, delete, download)."""
    files = {}

    def __init__(self, token=None):
        pass

    def create_repo(self, repo, private=False, exist_ok=False):
        assert private, "checkpoint repos must be private"

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=""):
        FakeHub.files[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def list_repo_files(self, repo):
        return list(FakeHub.files)

    def delete_file(self, path, repo, commit_message=""):
        FakeHub.files.pop(path, None)


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    import huggingface_hub
    FakeHub.files = {}
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)

    def dl(repo, name, token=None):
        p = tmp_path / "hf_cache" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(FakeHub.files[name])
        return str(p)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", dl)
    return FakeHub


def test_store_saves_keeps_two_and_restores_from_hub_in_fresh_session(tmp_path, fake_hub):
    st = checkpoint.Store(tmp_path / "a", repo="me/ck", token="t", keep=2, prefix="train", log=lambda *_: None)
    for step in (10, 20, 30):
        st.save({"w": torch.full((3,), float(step))}, step)
        st.wait(); time.sleep(0.05)
    local = sorted(f.name for f in (tmp_path / "a").iterdir())
    assert local == ["ckpt_000000020.pt", "ckpt_000000030.pt"]
    assert "train/ckpt_000000030.pt" in fake_hub.files
    # fresh session: empty local folder, must come back from the hub
    st2 = checkpoint.Store(tmp_path / "b", repo="me/ck", token="t", prefix="train", log=lambda *_: None)
    p = st2.latest()
    assert p.name == "ckpt_000000030.pt" and torch.load(p)["w"][0].item() == 30.0
    # shards: put, then a fresh store sees them as done
    f = tmp_path / "a" / "shard_00000.npz"; np.savez(f, x=np.arange(2))
    st.put_file(f); st.wait()
    st3 = checkpoint.Store(tmp_path / "c", repo="me/ck", token="t", prefix="train", log=lambda *_: None)
    assert st3.has("shard_00000.npz") and not st3.has("shard_00001.npz")
    assert st3.fetch("shard_00000.npz").exists()


def test_store_without_token_is_local_only(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    msgs = []
    st = checkpoint.Store(tmp_path, repo="me/ck", log=msgs.append)
    assert st.api is None and any("no HF_TOKEN" in m for m in msgs)
    st.save({"x": 1}, 5)
    assert st.latest().name == "ckpt_000000005.pt"


def test_time_guard():
    g = checkpoint.TimeGuard(1.0, start=time.time() - 3700)
    assert g.stop() and not checkpoint.TimeGuard(1.0).stop() and not checkpoint.TimeGuard(None).stop()


def test_time_guard_stops_training_and_rerun_finishes(tmp_path):
    from student import resume_drill, train as strain
    sp = resume_drill.fake_splits()
    st = checkpoint.Store(tmp_path / "s", log=lambda *_: None)
    q = dict(preset="toy", epochs=1, bs=512, device="cpu", log=lambda *_: None, log_every=0, store=st)
    r1, _ = strain.train(sp, "soft", guard=checkpoint.TimeGuard(0.0), **q)       # guard fires at once
    assert r1["stopped"] and r1["global_step"] == 1
    r2, _ = strain.train(sp, "soft", **q)
    assert not r2["stopped"] and "test" in r2


def test_resume_drill_passes_on_cpu():
    r = subprocess.run([sys.executable, "-m", "student.resume_drill", "--device", "cpu"], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    assert "RESUME DRILL: PASS" in r.stdout, r.stdout + r.stderr


def test_rng_state_restores_after_device_or_dtype_change():
    """A checkpoint loaded with map_location='cuda' hands back the RNG ByteTensor on the GPU; set_rng_state must
    still work (the Kaggle drill failed here). Simulated by changing the tensor's dtype and wrapping it."""
    import torch
    from student.checkpoint import rng_state, set_rng_state
    s = rng_state()
    want = torch.rand(5)
    s["torch"] = s["torch"].to(torch.int64)            # not a ByteTensor any more
    set_rng_state(s)
    assert torch.equal(torch.rand(5), want)
