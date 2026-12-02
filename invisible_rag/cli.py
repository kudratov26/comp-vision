"""Command-line interface: real-time rag invisibility from a camera."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .capture import (
    capture_background,
    open_capture,
    parse_source,
    read_frame,
    rewind,
)
from .detect import COLOR_PRESETS, MODES, DetectionConfig, RagDetector, color_ranges
from .invisibility import apply_invisibility

WINDOW = "invisible-rag"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="invisible-rag",
        description="Detect a rag (cloth) with a camera and make it invisible.",
    )
    p.add_argument("--source", default="0",
                   help="camera index (e.g. 0) or path to a video file (default: 0)")
    p.add_argument("--width", type=int, default=None, help="requested capture width")
    p.add_argument("--height", type=int, default=None, help="requested capture height")

    det = p.add_argument_group("detection")
    det.add_argument("--mode", choices=MODES, default="auto",
                     help="auto: hide whatever differs from background; "
                          "color: hide pixels matching a cloth color (default: auto)")
    det.add_argument("--color", default="green",
                     choices=sorted(COLOR_PRESETS),
                     help="cloth color preset for --mode color (default: green)")
    det.add_argument("--hsv", type=int, nargs=6, metavar=("LH", "LS", "LV", "UH", "US", "UV"),
                     default=None,
                     help="custom HSV bounds for --mode color, overriding --color")
    det.add_argument("--threshold", type=int, default=30,
                     help="difference threshold for auto mode (default: 30)")
    det.add_argument("--min-area", type=float, default=800.0,
                     help="ignore detected blobs smaller than this many px (default: 800)")
    det.add_argument("--kernel-size", type=int, default=5, help="morphology kernel (default: 5)")
    det.add_argument("--dilate", type=int, default=2, help="mask dilation iterations (default: 2)")
    det.add_argument("--blur", type=int, default=5, help="pre-blur kernel size (default: 5)")
    det.add_argument("--feather", type=int, default=11,
                     help="edge feather blur for seamless blending; 0 = hard edge (default: 11)")

    bg = p.add_argument_group("background")
    bg.add_argument("--background-seconds", type=float, default=2.0,
                    help="seconds to collect frames for the background reference (default: 2.0)")
    bg.add_argument("--background-image", type=Path, default=None,
                    help="use a saved image as the background instead of capturing")

    out = p.add_argument_group("output")
    out.add_argument("--no-display", action="store_true", help="don't open a preview window")
    out.add_argument("--output", type=Path, default=None, help="write the result to a video file")
    out.add_argument("--window-name", default=WINDOW, help="preview window title")
    out.add_argument("--snapshots-dir", type=Path, default=Path("snapshots"),
                     help="where 's' snapshots are saved (default: ./snapshots)")
    return p


def _build_detector(args: argparse.Namespace, mode: str) -> RagDetector:
    hsv_ranges = []
    if args.hsv is not None:
        lo = tuple(args.hsv[0:3])
        hi = tuple(args.hsv[3:6])
        hsv_ranges = [(lo, hi)]
    elif mode == "color":
        hsv_ranges = color_ranges(args.color)
    cfg = DetectionConfig(
        mode=mode,
        threshold=args.threshold,
        min_area=args.min_area,
        kernel_size=args.kernel_size,
        dilate_iterations=args.dilate,
        blur_ksize=args.blur,
        hsv_ranges=hsv_ranges,
    )
    return RagDetector(cfg)


def _load_background_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"could not read background image: {path}")
    return img


def _make_writer(path: Path, frame_shape: tuple[int, int], fps: float) -> cv2.VideoWriter:
    height, width = frame_shape
    ext = path.suffix.lower()
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if ext == ".avi" else "mp4v"))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), fourcc, fps if fps > 0 else 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open output video for writing: {path}")
    return writer


def _highgui_available() -> bool:
    """Probe whether OpenCV has a working GUI backend (not a headless build / no display)."""
    try:
        cv2.namedWindow("_probe_", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("_probe_")
        return True
    except cv2.error:
        return False


def run(args: argparse.Namespace) -> int:
    source = parse_source(args.source)
    cap = open_capture(source, width=args.width, height=args.height)
    writer: cv2.VideoWriter | None = None
    display = not args.no_display
    if display and not _highgui_available():
        print("warning: no GUI available (headless OpenCV or no display); running without "
              "preview. Use --no-display to silence, --output PATH to save video.",
              file=sys.stderr)
        display = False
    mode = args.mode
    show_debug = False
    snapshots = args.snapshots_dir

    try:
        # --- background reference --------------------------------------
        if args.background_image is not None:
            background = _load_background_image(args.background_image)
        else:
            if display:
                print("Capturing background... keep the scene clear.", file=sys.stderr)
            background = capture_background(cap, seconds=args.background_seconds)
            rewind(cap)  # no-op for live cameras; restart video files
        background = np.ascontiguousarray(background)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 1:
            fps = 30.0
        if args.output is not None:
            writer = _make_writer(args.output, background.shape[:2], fps)

        if display:
            print(f"Running (mode={mode}). Keys: q=quit b=background m=mode d=debug s=snapshot",
                  file=sys.stderr)
        else:
            print(f"Running (mode={mode}) headless.", file=sys.stderr)

        # --- main loop ---------------------------------------------------
        detector = _build_detector(args, mode)
        while True:
            frame = read_frame(cap)
            if frame is None:
                break  # end of stream or read failure

            mask = detector.detect(frame, background)
            result = apply_invisibility(frame, background, mask, feather=args.feather)

            if writer is not None:
                out_frame = result
                if out_frame.shape[:2] != background.shape[:2]:
                    out_frame = cv2.resize(out_frame, (background.shape[1], background.shape[0]))
                writer.write(out_frame)

            if display:
                view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if show_debug else result
                try:
                    cv2.imshow(args.window_name, view)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    print(f"warning: preview window unavailable ({exc}); continuing headless",
                          file=sys.stderr)
                    display = False
                else:
                    if key in (ord("q"), 27):  # q or Esc
                        break
                    if key == ord("b"):
                        print("Recapturing background... keep the scene clear.", file=sys.stderr)
                        background = capture_background(cap, seconds=args.background_seconds)
                        background = np.ascontiguousarray(background)
                    elif key == ord("m"):
                        mode = "color" if mode == "auto" else "auto"
                        detector = _build_detector(args, mode)
                        print(f"mode={mode}", file=sys.stderr)
                    elif key == ord("d"):
                        show_debug = not show_debug
                    elif key == ord("s"):
                        snapshots.mkdir(parents=True, exist_ok=True)
                        shot = snapshots / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                        cv2.imwrite(str(shot), result)
                        print(f"saved {shot}", file=sys.stderr)
        return 0
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        _destroy_all_windows()


def _destroy_all_windows() -> None:
    """Close any preview windows; never raise (headless builds can't)."""
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, cv2.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
