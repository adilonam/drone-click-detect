# drone-click-detect

Click-to-select object detection on a live camera / drone video stream. While watching the feed, the operator draws a box around any object, and the system then detects and tracks objects that look like it in later frames, with no dataset or training beforehand. The starter uses Ultralytics YOLOE visual prompting.

## Quick start

1. Open this repo in the devcontainer (VS Code "Reopen in Container") or in GitHub Codespaces.
2. Open a notebook and run the cells:
   - `notebooks/01_yoloe_visual_prompt_bytetrack.ipynb` — YOLOE visual prompt + ByteTrack (fast)
   - `notebooks/02_sam2_track.ipynb` — SAM2 tracking seeded from `car.png` (exact instance)
   - `notebooks/03_test_draw_crop.ipynb` — pick a video frame, draw a box with the mouse, save the crop
   - `notebooks/test_visual_prompt.ipynb` — earlier YOLOE smoke test

Assets download into `download/` from Google Drive (gitignored). Both approach notebooks prefer CUDA FP16, then MPS, then CPU.

Outside the devcontainer: `pip install -r requirements.txt`, then `jupyter lab`.

### Streamlit app (SAM2)

```bash
streamlit run app.py
```

Upload a video (or give a path), play it, pick a frame, drag a rectangle on the object, then run SAM2 tracking. The app writes `tracked.mp4`, `detections.csv` and `detections.json` to `runs/streamlit/` and shows the detection log. Tracking logic lives in `src/sam2_tracker.py`.

## Milestones

1. **Prototype:** working click-to-detect on video.
2. **Final version:** real-time processing, live stream, integration with the existing YOLO pipeline, and accelerator optimization.

## Hardware

The target machine has an Axelera AI (Metis) accelerator card. Porting and optimization for it are planned for a later step.
The systems works with two cameras. 

Camera 1 (initial detection): IDS U3-31J0CP Rec 2.2
8,1 MP (2856x2848 px)
48,7 fps
Color

Camera 2: teledyne Q-21A230-PA
21 mp (5120x4096 px)
12-bit resolution
153 fps
Black-white