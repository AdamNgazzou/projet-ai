# Session objective

Deliver Project 2 "Energy Demand Forecasting" (Bachelor 3 ML, Dr. Asma Mansour) end to end. The deliverables are:

- a CPU-friendly Colab notebook that runs top to bottom
- a Gradio app ready for Hugging Face Spaces, showing the 24-hour forecast with a 90% uncertainty band, each hour's level (Low/Medium/High/Peak) and sub-meter shares
- a model card
- presentation notes

Authorized target of change:
- Everything under /home/lenovo/projet-ai. Projects 1, 3 and 4 of the PDF are out of scope.

Source-of-truth context:
- docs/plans/energy-forecasting/energy-forecasting-execplan.md (units U0–U10, the proof for each unit, decisions)
- Assignment: /mnt/c/Users/LENOVO/Downloads/ML_Projects_Bachelor3.pdf, pages 1, 2 and 4

Workspace:
- The current directory, as a local git repo on `main`. No remote. Commits carry no AI co-author trailer, at the user's request.

Workflow (adapted; no Teamboost tracker or PRs here):
- build-loop discipline: one unit at a time, proof, commit, then update the plan's Progress and Resume-here
- execution-planning: keep the ExecPlan true as the work moves
- testing-strategy: the checkpoint in the plan (leakage tests, a fresh-kernel run, reproducibility, app tests)

Where the work stops:
- At a tested local `hf_space/` folder and a finished notebook. Pause before anything external: uploading to Hugging Face and sharing Colab use the user's own accounts.

Done when:
- Every common requirement on PDF p.1 and every Project 2 item on p.2 is visibly covered in the notebook.
- The best forecaster beats the seasonal-naive baseline on test MAE; the classifier beats Dummy macro F1; the test coverage of the 90% band falls between 85% and 95%.
- `pytest` passes, a fresh-kernel `nbconvert --execute` passes in under 25 minutes on this laptop, and a clean venv built from `hf_space/requirements.txt` serves predictions.
- MODEL_CARD.md and docs/presentation-notes.md exist, and the plan's Outcomes section is filled in.

Avoid:
- Random K-fold or shuffled splits on time series; fitting scalers, K-means or thresholds on test data.
- Heavy searches that don't fit about 2.6 GB of free RAM on CPU.
- Clever code the user can't explain line by line.
