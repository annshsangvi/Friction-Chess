"""Big run on Modal (one GPU, default L4), same code and same Hugging Face resume as kaggle_big_run.ipynb.

Why Modal: Kaggle's T4 x2 queue was ~1,900 deep and Kaggle no longer has a single-GPU or P100 option (P100 retired
15 Sep 2026). Modal's Starter plan gives $30 of compute every month (with a card on file); set the spend limit so
nothing beyond the credit is ever charged (see BIG_RUN.md, "Run on Modal").

One call runs label -> build -> train (s6v2 then m23v2 on the same GPU) until done or until --hours is used up.
Everything is saved to the private HF repo <you>/friction-ckpt exactly as on Kaggle, so a stopped, preempted or
re-launched run continues where it left off, and Kaggle sessions can pick up from it too.

    pip install modal && modal setup                                   # once, on the Mac
    modal secret create huggingface HF_TOKEN=hf_...                    # once: a WRITE token
    modal run --detach student/modal_big_run.py                        # both models, up to 20 h
    modal run --detach student/modal_big_run.py --presets s6v2 --hours 8
    modal run student/modal_big_run.py --results                         # print RESULTS_BIG.txt from HF (no GPU)
"""
import modal

BRANCH = "claude/project-thread-xd9lsg"
REPO_URL = "https://github.com/annshsangvi/Friction-Chess.git"
GPU = "L4"                    # $0.000206/s; T4 is cheaper per hour but 3x+ slower at fp32 training and has no native bf16
USD_PER_HOUR = 0.000206 * 3600 + 4 * 0.0000131 * 3600 + 24 * 0.00000222 * 3600   # GPU + 4 cores + 24 GiB, Dec 2026 prices

app = modal.App("friction-big-run")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("torch", "numpy", "transformers", "accelerate", "huggingface_hub", "python-chess",
                      "zstandard", "requests"))
secret = modal.Secret.from_name("huggingface")       # holds HF_TOKEN


@app.function(image=image, gpu=GPU, cpu=4, memory=24 * 1024, timeout=24 * 3600, secrets=[secret],
              retries=modal.Retries(max_retries=2, initial_delay=60.0))
def big_run(presets: str, hours: float, branch: str):
    import os, subprocess, sys, time
    from pathlib import Path
    from huggingface_hub import HfApi

    t0 = time.time()
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = api.whoami()["name"] + "/friction-ckpt"
    print("saves go to the private repo", repo, flush=True)
    names = set(api.list_repo_files(repo))
    missing = [n for n in ("big/games/lichess_done.json", "big/games/otb_done.json") if n not in names]
    if missing:
        raise SystemExit("Games are not selected yet (missing " + ", ".join(missing) + "): run the selection first.")
    print("games are selected;", sum(n.startswith("big/labels/") for n in names), "files already labelled", flush=True)

    code = Path("/root/repo")
    if not code.exists():
        subprocess.run(["git", "clone", "-q", "-b", branch, REPO_URL, str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "log", "--oneline", "-1"], check=True)
    subprocess.run(["nvidia-smi", "-L"])

    # one deadline for this call; a preemption restart gets a fresh one (and resumes from HF)
    deadline = int(t0 + min(hours, 23.0) * 3600)
    work, scratch = Path("/root/work"), Path("/tmp/big")
    work.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "student.run_big", "--work", str(work), "--scratch", str(scratch), "--hf-repo", repo,
           "--deadline", str(deadline), "--gpus", "1", "--presets", presets]
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_REPO=repo, HF_HUB_DISABLE_PROGRESS_BARS="1")
    rc = 1
    for attempt in (1, 2, 3):                   # same retry rule as the Kaggle notebook: 0 done, 3 stopped (saved)
        if deadline - time.time() <= 600:
            print("deadline reached, no more retries", flush=True)
            break
        rc = subprocess.run(cmd, cwd=code, env=env).returncode
        if rc in (0, 3):
            break
        print(f"attempt {attempt} ended with error {rc} (resumes from the last save)", flush=True)

    # logs to HF too (Modal keeps logs only 1 day on Starter)
    stamp = time.strftime("%Y%m%d-%H%M", time.gmtime(t0))
    try:
        api.upload_folder(repo_id=repo, folder_path=str(work), path_in_repo=f"big/logs/modal-{stamp}",
                          allow_patterns=["*.log", "*.csv", "*.txt"], commit_message=f"modal run logs {stamp}")
    except Exception as e:                       # never lose the result over a log upload
        print("log upload failed:", e, flush=True)
    res = work / "RESULTS_BIG.txt"
    print(res.read_text() if res.exists() else "STOPPED (no result file): see the logs", flush=True)
    used = (time.time() - t0) / 3600
    print(f"MODAL RUN FINISHED (exit {rc}): {used:.2f} h on {GPU}, about ${used * USD_PER_HOUR:.2f} of credit", flush=True)
    return rc


@app.function(image=image, secrets=[secret], timeout=600)
def fetch_results():
    import os
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = api.whoami()["name"] + "/friction-ckpt"
    try:
        return open(hf_hub_download(repo, "big/RESULTS_BIG.txt", token=os.environ["HF_TOKEN"])).read()
    except Exception as e:
        return f"no big/RESULTS_BIG.txt on {repo} yet ({type(e).__name__})"


@app.local_entrypoint()
def main(presets: str = "s6v2,m23v2", hours: float = 20.0, branch: str = BRANCH, results: bool = False):
    if results:
        print(fetch_results.remote())
        return
    print(f"starting on {GPU}: presets {presets}, at most {hours} h (~${hours * USD_PER_HOUR:.0f} of the $30 monthly credit)")
    rc = big_run.remote(presets, hours, branch)
    print("exit", rc, "(0 = all models trained, 3 = stopped at the time limit, saved: run again to continue)")
