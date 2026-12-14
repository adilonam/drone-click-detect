# AGENTS.md

Guidance for coding agents in this repo.

## Goal

Click or specify an area on a live camera/drone stream to select an object; the system keeps detecting that object and similar ones across the video stream, with no training. Next step: estimate the object's movement. Starter: Ultralytics **YOLOE** visual prompts (`notebooks/test_visual_prompt.ipynb`).

## Layout

```
.devcontainer/   # Dockerfile + devcontainer.json
notebooks/       # experiments (start with test_visual_prompt.ipynb)
data/            # local samples only (gitignored)
src/             # add when code is reusable
```

## Dev environment

- Open in the **devcontainer** (builds from `.devcontainer/Dockerfile`, Python 3.11).
- Deps: `pip install -r requirements.txt` (runs automatically via `postCreateCommand`).
- Target hardware later: Axelera Metis (YOLOE → ONNX → Axelera). Prompted exports bake in the prompt.

## Conventions

- Clear notebook outputs before commit.
- Small, focused changes; simple readable code.
- Do not commit `*.pt`, `*.mp4`, `runs/`, or client data/secrets.
- Report only measured results — no invented benchmarks.

## Milestones

1. **Prototype:** click or draw a box on a frame → keep detecting that object and similar ones on the stream.
2. **Movement:** track the selected object over time and estimate its motion.
3. **Final:** real-time live stream, YOLO pipeline integration, accelerator optimization.
