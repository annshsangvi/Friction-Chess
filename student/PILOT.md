# Student pilot (about 3 Kaggle GPU hours at most)

**Question:** does training a small chess model on Allie's move probabilities ("soft labels") beat training it on the
moves people actually played, using the same positions? If yes by the agreed margin (>= 1 pp top-1 or >= 0.03
log-loss) we do the big labelling run; if not, we skip it and just use lots of real games.

**What it does** (all code is in this folder, nothing here uses player data):
1. `lichess_games.py` streams Lichess Oct 2026 (CC0) and keeps 8,000 clocked games, both players 2000+.
2. `allie_label.py` loads Allie 2.0 (BF16, PyTorch backend) and labels every position of every game with ONE forward
   pass per game (Allie is a causal transformer, so a single pass gives its prediction at every move). It first checks
   itself against Allie's own `predict()`. About 500k positions.
3. `dataset.py` splits the games by time: first 80% train, next 5% validation, last 15% test (later games).
4. `run_pilot.py` trains two identical 6.6M-parameter students (`model.py`): one on real moves only, one on Allie's
   probabilities + win/draw/loss + real move (loss: 0.7 x soft + 0.3 x real + 0.2 x WDL). It prints test top-1 and
   log-loss for both, and Allie's own score on the same test positions, and a GO / NO-GO.
5. `time_student.py` times an untrained student (speed does not need training).

## What you do
1. kaggle.com > Create > New Notebook > File > Import Notebook > paste/upload `student/kaggle_student_pilot.ipynb`
   (from the repo branch `claude/project-thread-2mrcd9`).
2. Right panel: Accelerator **GPU T4 x2** (or P100), Internet **On**.
3. Run the cells **one at a time**. The first cell clones the repo fresh and prints the commit: check it matches the
   one in the chat. Copy back what each cell asks for (shown in the notebook).
4. Mac speed (optional, 1 minute): in the repo folder `python -m student.time_student` (needs `pip install torch python-chess`).

## Notes
- Allie 2.0 needs ~11-13 GB of the 15 GB T4: do not run anything else on the GPU while labelling.
- If labelling hits out-of-memory it halves the batch by itself; if it stops, run the cell again (it resumes).
- Whole-game labelling speed is unmeasured. Phase 1 measured 9-50 ms per position for single or batched *decoding*; this
  path is different. If it is slower than ~20 ms per position, stop and tell me.
- Limits of the pilot (honest): Lichess 2000+ blitz/rapid games, not elite OTB; one seed, one student size; the test
  games are later Lichess games from the same month, not the November OTB set. It answers "do soft labels help",
  not "how good will the final student be".
- Tested here: encoding, move vocabulary identical to Allie's, whole-game inputs identical to what `Allie.analyze` builds
  (using Allie's own source), label alignment, losses, training loop, parsing. NOT tested here (no GPU, no model
  download in my sandbox): the real Allie forward on a T4. The self-check in step 2 covers that.
