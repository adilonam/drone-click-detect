# drone-click-detect

Click-to-select object detection on a live camera / drone video stream. While watching the feed, the operator draws a box around any object, and the system then detects and tracks objects that look like it in later frames, with no dataset or training beforehand. The starter uses Ultralytics YOLOE visual prompting.

## Quick start

1. Open this repo in the devcontainer (VS Code "Reopen in Container") or in GitHub Codespaces.
2. Open `notebooks/test_visual_prompt.ipynb` and run the cells.

Outside the devcontainer: `pip install -r requirements.txt`, then `jupyter lab`.

## Milestones

1. **Prototype:** working click-to-detect on video.
2. **Final version:** real-time processing, live stream, integration with the existing YOLO pipeline, and accelerator optimization.

## Hardware

The target machine has an Axelera AI (Metis) accelerator card. Porting and optimization for it are planned for a later step.
