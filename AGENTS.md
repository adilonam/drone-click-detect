# AGENTS.md

Guidance for coding agents in this repo.

## Goal

Click or specify an area on a live camera/drone stream to select an object; the system keeps detecting that object and similar ones across the video stream, with no training. Next step: estimate the object's movement. Starter: Ultralytics **YOLOE** visual prompts (`notebooks/test_visual_prompt.ipynb`). Compare with SAM2 tracking in `notebooks/02_sam2_track.ipynb`.

## Layout

```
.devcontainer/   # Dockerfile + devcontainer.json
notebooks/       # experiments (00 read video, 01 YOLOE, 02 SAM2, 03 draw/crop a frame)
data/            # local samples only (gitignored)
download/        # Colab/local assets (gitignored)
src/             # reusable code (sam2_tracker.py)
app.py           # Streamlit app: upload video, draw box, SAM2 track (streamlit run app.py)
```

## Dev environment

- Open in the **devcontainer** (builds from `.devcontainer/Dockerfile`, Python 3.11).
- Deps: `pip install -r requirements.txt` (runs automatically via `postCreateCommand`).
- Target hardware later: Axelera Metis (YOLOE → ONNX → Axelera). Prompted exports bake in the prompt.
- Colab notebooks use `/content/download` and `/content/runs`.

## Conventions

- Clear notebook outputs before commit.
- Small, focused changes; simple readable code.
- Do not commit `*.pt`, `*.mp4`, `runs/`, `download/`, or client data/secrets.
- Report only measured results — no invented benchmarks.

## Milestones

1. **Prototype:** click or draw a box on a frame → keep detecting that object and similar ones on the stream.
2. **Movement:** track the selected object over time and estimate its motion.
3. **Final:** real-time live stream, YOLO pipeline integration, accelerator optimization.

## Extra rules

- For GitHub tasks, prefer the `gh` CLI (`gh auth`, `gh pr`, `gh api`).
- if conda is there use conda activate drone-click-detect if not conda available continue with python or pip directly