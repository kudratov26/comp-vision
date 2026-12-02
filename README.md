# invisible-rag

Detect a **rag** (any piece of cloth) with a camera and make it **invisible**
using computer vision — a real-time invisibility effect built on OpenCV.

The app captures a clean background, finds the rag in each frame, and composites
the background back over it.

## Requirements

- Python 3.10+
- A webcam (or a video file / image as the source)

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .            # add ".[dev]" for tests
```

## Run

```bash
invisible-rag                 # or: python -m invisible_rag
```

**Stand in front of nothing / keep the camera still for a moment** while the
background is captured, then hold up your rag. See `--help` for options.

### Keyboard controls (window mode)

| Key | Action                              |
|-----|-------------------------------------|
| `q` / `Esc` | quit                        |
| `b` | recapture the background            |
| `m` | toggle detection mode (auto/color)  |
| `d` | toggle mask/debug view              |
| `s` | save a snapshot                     |

### Detection modes

- `auto` — hide anything that differs from the captured background.
- `color` — hide pixels matching a cloth color range; works even when the rag
  is held in your hand. Use `--color green` (etc.) or `--hsv LOWER UPPER`.

### Headless / video file

```bash
invisible-rag --source clip.mp4 --no-display --output out.mp4
```

## Tests

```bash
pytest
```
