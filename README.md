# AirDraw

Draw in the air with your index finger. Python + OpenCV + MediaPipe, no browser, no configuration.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.x-orange)

---

## What it does

Your webcam feed fills the window. Raise your index finger and move it — a neon stroke follows your fingertip in real time. Strokes fade out after 8 seconds. Switch colors, undo strokes, and save screenshots, all without touching a mouse.

## Setup

**Requirements:** Python 3.9+, a webcam.

```bash
git clone https://github.com/jarvis0869/airdraw.git
cd airdraw
pip install opencv-python mediapipe numpy
python air_draw.py
```

The `hand_landmarker.task` model file (~7.5 MB) is included in the repo.

## Gestures

| Gesture | Action |
|---|---|
| Index finger up only | Draw |
| Index + middle up | Pause / lift pen |
| All fingers down (fist) | Undo last stroke |

## Keyboard shortcuts

| Key | Action |
|---|---|
| `1` | Cyan (default) |
| `2` | Neon green |
| `3` | Neon pink |
| `4` | Neon orange |
| `5` | White |
| `S` | Save screenshot as `airdraw_YYYYMMDD_HHMMSS.png` |
| `C` | Clear all strokes |
| `Q` | Quit |

## How it works

Three decoupled threads running in parallel:

- **Webcam thread** — captures frames at 1280×720 and writes to shared state
- **MediaPipe thread** — reads frames, runs hand landmark detection, writes fingertip position + gesture to shared state
- **Render loop (main thread)** — reads shared state, updates stroke geometry, draws neon glow (three-pass: outer blur → inner blur → sharp core), updates HUD, calls `imshow`

OpenCV's `imshow` must run on the main thread — the architecture enforces this. The MediaPipe thread restarts automatically if it crashes.

Strokes are stored with a timestamp. The render loop ages each stroke and linearly fades alpha from 1.0 → 0.0 between 8–11 seconds, then removes them.

## Neon rendering

Each stroke is drawn in three passes:

1. **Outer glow** — thick line (18px), heavy Gaussian blur (21×21), blended at 40% opacity
2. **Inner glow** — medium line (8px), light Gaussian blur (9×9), blended at 60% opacity
3. **Core** — thin line (2px), solid, in the selected color
