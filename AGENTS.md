# AGENTS.md

Guidance for coding agents working in this repository.

## Project goal

Add a **click-to-select (visual prompt) detection** feature to an existing YOLO-based drone detection setup.
While watching a live camera / drone video stream, the operator draws a box around any object; the system then
detects and tracks objects that look like it in later frames, **without a dataset or prior training**
(open-vocabulary / visual-prompt detection). The starting approach is Ultralytics **YOLOE** visual prompting
(`visual_prompts` + `refer_image`), see `notebooks/test_visual_prompt.ipynb`.

## Repo layout

```
.
├── .devcontainer/devcontainer.json   # dev environment (Microsoft Python 3.11 image)
├── notebooks/
│   └── test_visual_prompt.ipynb     # starter test notebook (YOLOE visual prompts)
├── AGENTS.md
├── README.md
├── requirements.txt
└── .gitignore
```

`src/` does not exist yet. When code becomes reusable (prompt handling, stream reader, UI), move it into a
`src/` package and import it from the notebooks.

## Dev environment

- Use the devcontainer: `.devcontainer/devcontainer.json` (image `mcr.microsoft.com/devcontainers/python:3.11`).
- Python **3.11**.
- Install dependencies with `pip install -r requirements.txt` (the devcontainer does this in `postCreateCommand`).

## Conventions

- Keep notebooks **output-free** when committing (clear outputs before commit).
- Keep changes small and focused; prefer simple, readable code.
- Put sample data under `data/` (ignored by git). Do not commit model weights (`*.pt`), videos (`*.mp4`) or `runs/`.
- Do not invent benchmark numbers; report only measured results.

## Milestones

1. **Milestone 1 - prototype:** working click-to-detect on video. The operator draws a box on a frame and the
   selected object is detected in later frames.
2. **Milestone 2 - final version:** real-time processing of the live stream, integration with the existing YOLO
   drone detection pipeline, and optimization for the target accelerator.

## Hardware

The target machine has an **Axelera AI (Metis)** accelerator card. Deployment and porting to it are a later step.
Planned export path: prompted YOLOE model -> **ONNX** -> Axelera toolchain. Note that exported models bake in the
prompt, so changing the selected object means re-exporting or keeping the prompt step on the host.

## Data and secrets

**Never commit client data, videos, images, credentials, tokens or client-identifying information.**
