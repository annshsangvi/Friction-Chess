# Scale test (about 4 Kaggle GPU hours)

Question: the pilot's student (6.6M parameters, 436k positions) reached 44.4% top-1 / 1.793 log-loss on Lichess 2000+ test
positions, against Allie's 60.9% / 1.141, and was still improving. How much does 6.5x more labelled data help?
Same model, same recipe, same validation and test games as the pilot, ~2.8M training positions (43,000 games).

Notebook: `student/kaggle_student_scale.ipynb` (branch `claude/project-thread-2mrcd9`). Run its cells one at a time.

Changes since the pilot: the dataset is built straight into memory-mapped files on disk (peak RAM small, 4 workers),
training checkpoints after every epoch and resumes, the best model is saved to `/kaggle/working/student_scale.pt`.

Files: ~1.5 GB labels, ~5 GB data, well under Kaggle's 20 GB output limit. Click "Save Version" at the end if you want
Kaggle to keep `student_scale.pt` (26 MB) and `scale_result.json`.

## Mac speed (the real target), 2 minutes, optional
    git clone -b claude/project-thread-2mrcd9 https://github.com/annshsangvi/Friction-Chess.git ~/friction_student
    cd ~/friction_student
    ~/Desktop/"Chess Engine Expiremental"/v2/.venv312/bin/python -m student.time_student --device mps
    ~/Desktop/"Chess Engine Expiremental"/v2/.venv312/bin/python -m student.time_student --device cpu
(That venv already has torch; if it complains about `chess` run `.../.venv312/bin/pip install python-chess`.)
