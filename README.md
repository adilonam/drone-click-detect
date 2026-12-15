# drone-click-detect

Click-to-select object detection on a live camera / drone video stream. While watching the feed, the operator draws a box around any object, and the system then detects and tracks objects that look like it in later frames, with no dataset or training beforehand. The starter uses Ultralytics YOLOE visual prompting.

## Quick start

1. Open this repo in the devcontainer (VS Code "Reopen in Container") or in GitHub Codespaces.
2. Open a notebook and run the cells:
   - `notebooks/01_yoloe_visual_prompt_bytetrack.ipynb` — YOLOE visual prompt + ByteTrack (fast)
   - `notebooks/02_sam2_track_yolo_dinov2.ipynb` — SAM2 tracking seeded from `car.png` (exact instance)
   - `notebooks/test_visual_prompt.ipynb` — earlier YOLOE smoke test

Assets download into `download/` from Google Drive (gitignored). Both approach notebooks prefer CUDA FP16, then MPS, then CPU.

Outside the devcontainer: `pip install -r requirements.txt`, then `jupyter lab`.

## Milestones

1. **Prototype:** working click-to-detect on video.
2. **Final version:** real-time processing, live stream, integration with the existing YOLO pipeline, and accelerator optimization.

## Hardware

The target machine has an Axelera AI (Metis) accelerator card. Porting and optimization for it are planned for a later step.
