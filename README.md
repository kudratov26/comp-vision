# invisible-rag

Detect a **rag** (any piece of cloth) with a camera and make it **invisible**
using computer vision — a real-time invisibility effect built on OpenCV.

The app captures a clean background, finds the rag in each frame, and composites
the background back over it, with soft-edged blending so the rag disappears
cleanly.

## Requirements

- Python 3.10+
- A webcam (or a video file / image as the source)

## Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # add ".[dev]" for tests
```

On a machine with **no display** (server/CI), install `opencv-python-headless`
instead of `opencv-python`, and always pass `--no-display`.

## Run

```bash
invisible-rag                      # or: python -m invisible_rag
```

**Keep the camera still and the scene clear** (no rag) for ~2 seconds while the
background is captured, then hold up your rag. `Ctrl-C` or `q` to quit.

```bash
invisible-rag --help
```

### Keyboard controls (window mode)

| Key | Action |
|-----|--------|
| `q` / `Esc` | quit |
| `b` | recapture the background |
| `m` | toggle detection mode (`auto` / `color`) |
| `d` | toggle mask / debug view |
| `s` | save a snapshot |

### Detection modes

- **`auto`** (default) — hide anything that differs from the captured
  background. Works with any rag, no color needed; also hides any other new
  object in frame.
- **`color`** — hide only pixels matching a cloth color range. Works even when
  the rag is held in your hand. Use a **solid-color rag**.

  ```bash
  invisible-rag --mode color --color green
  invisible-rag --mode color --hsv 35 60 40 85 255 255   # custom HSV bounds
  ```

  Presets: `red orange yellow green blue purple white black`.
  HSV is OpenCV ranges (H 0–179, S/V 0–255); out-of-range values are clamped.

### Tuning

| Flag | Effect |
|------|--------|
| `--threshold N` | difference sensitivity for `auto` mode (higher = less sensitive) |
| `--min-area PX` | ignore detected blobs smaller than this many pixels |
| `--kernel-size N` / `--dilate N` / `--blur N` | mask morphology cleanup |
| `--feather N` | edge softness for seamless blending; `0` = hard edge |
| `--background-seconds S` | how long to collect the background reference |
| `--background-image PATH` | use a saved image as the background |

### Camera, video file, or headless output

```bash
# choose camera
invisible-rag --source 1

# video file in, video file out, no window
invisible-rag --source clip.mp4 --no-display --output out.mp4

# saved background reference
invisible-rag --background-image empty_scene.png
```

Snapshots (`s`) go to `./snapshots/`. Video outputs go wherever `--output` points.

## How it works

1. **Background capture** — a per-pixel temporal *median* over N frames (robust
   to noise), or a saved image (`invisible_rag.capture`).
2. **Rag detection** — produce a binary mask of pixels to hide
   (`invisible_rag.detect.RagDetector`):
   - `auto`: `absdiff(frame, background)` → blur → threshold → morphological
     open/close → dilate → connected-component area filter.
   - `color`: HSV `inRange` against a cloth-color preset (e.g. `green`; red
     wraps across hue 0 with two ranges), then the same cleanup.
3. **Invisibility** — alpha-composite the background over masked pixels, with
   optional Gaussian feathering of mask edges (`invisible_rag.invisibility`).

## Project layout

```
invisible_rag/
  capture.py       # source opening + temporal-median background capture
  detect.py        # RagDetector: auto + color modes, mask cleanup
  invisibility.py  # background compositing + edge feathering
  pipeline.py      # process_frame: detect -> render
  cli.py           # argparse CLI + real-time loop + keyboard controls
  __main__.py      # python -m invisible_rag
tests/             # unit tests + synthetic end-to-end (no camera needed)
```

## Tests

```bash
pytest
```

All tests run on synthetic frames; no camera or display required.

## Tips

- **A solid-color rag** works best in `color` mode; any cloth works in `auto`.
- **Good, even lighting** reduces false detections in `auto` mode.
- **Don't move the camera**; recapture the background with `b` if the scene
  changes.
- Raise `--min-area` to ignore small clutter; raise `--threshold` if `auto`
  mode reacts to noise/shadows.

## License

MIT — see [LICENSE](LICENSE).
