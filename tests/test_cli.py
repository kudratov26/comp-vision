"""CLI wiring + a synthetic end-to-end run through a video file (no camera)."""

import cv2
import numpy as np

from invisible_rag.cli import build_parser, main


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert args.source == "0"
    assert args.mode == "auto"
    assert args.color == "green"
    assert args.feather == 11
    assert args.background_seconds == 2.0
    assert args.no_display is False


def test_parser_rejects_unknown_mode():
    try:
        build_parser().parse_args(["--mode", "bogus"])
    except SystemExit:
        return
    raise AssertionError("expected argparse to reject unknown mode")


def test_main_returns_error_for_bad_source(tmp_path):
    rc = main(["--source", str(tmp_path / "nope.mp4"), "--no-display"])
    assert rc == 1


def _write_synthetic_video(path, size=160, n_frames=45, fps=15):
    """Smooth scene + a white 'rag' square sliding across after a clean intro."""
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.stack([xx % 128 + 64, yy % 128 + 64, (xx + yy) % 128 + 64], -1).astype(np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (size, size))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = base.copy()
        if i >= n_frames // 3:
            x = 20 + (i - n_frames // 3) % 80
            cv2.rectangle(frame, (x, 60), (x + 40, 100), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return base


def test_end_to_end_headless_video(tmp_path):
    src = tmp_path / "in.avi"
    base = _write_synthetic_video(src)
    out = tmp_path / "out.avi"

    rc = main([
        "--source", str(src),
        "--no-display",
        "--output", str(out),
        "--background-seconds", "0.4",
        "--feather", "0",
    ])
    assert rc == 0
    assert out.exists() and out.stat().st_size > 0

    # read the result back: it should contain frames and the white rag should be gone
    cap = cv2.VideoCapture(str(out))
    n = 0
    worst_rag = 0.0
    worst_rest = 0.0
    bg = base.astype(np.int16)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        f = frame.astype(np.int16)
        worst_rag = max(worst_rag, np.abs(f[60:100, 20:100] - bg[60:100, 20:100]).mean())
        worst_rest = max(worst_rest, np.abs(f[:50] - bg[:50]).mean())
    cap.release()
    assert n > 0
    # lossy output adds a little noise, but the ~60-90 level white rag must not appear
    assert worst_rag < worst_rest + 10.0


# --- headless / GUI-fallback regression tests ----------------------------

def test_highgui_available_false_when_gui_missing(monkeypatch):
    import cv2

    from invisible_rag import cli

    def boom(*a, **k):
        raise cv2.error("The function is not implemented")

    monkeypatch.setattr(cv2, "namedWindow", boom)
    assert cli._highgui_available() is False


def test_falls_back_to_headless_when_no_gui(monkeypatch, tmp_path):
    from invisible_rag import cli

    src = tmp_path / "in.avi"
    _write_synthetic_video(src)
    monkeypatch.setattr(cli, "_highgui_available", lambda: False)

    def no_imshow(*a, **k):  # must never be called in headless fallback
        raise AssertionError("imshow called in headless mode")

    monkeypatch.setattr(cv2, "imshow", no_imshow)
    rc = main(["--source", str(src), "--background-seconds", "0.4"])  # no --no-display
    assert rc == 0


def test_destroy_all_windows_never_raises(monkeypatch):
    import cv2

    from invisible_rag import cli

    def boom():
        raise cv2.error("not implemented")

    monkeypatch.setattr(cv2, "destroyAllWindows", boom)
    cli._destroy_all_windows()  # should swallow


def test_main_catches_cv2_error(monkeypatch):
    import cv2

    from invisible_rag import cli

    def raise_cv2(_args):
        raise cv2.error("opencv exploded")

    monkeypatch.setattr(cli, "run", raise_cv2)
    assert cli.main(["--no-display"]) == 1


def test_main_catches_keyboard_interrupt(monkeypatch):
    from invisible_rag import cli

    def raise_ki(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run", raise_ki)
    assert cli.main(["--no-display"]) == 130
