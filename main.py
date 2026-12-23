"""Live camera pose detection.

Usage:
    python main.py
    python main.py --camera 1
    python main.py --gui
    python main.py --skip 3
    python main.py --no-model
"""

import argparse
import threading
import time
from collections import deque

import cv2
import numpy as np

from image_to_point import (
    create_model,
    draw_keypoints,
    draw_bbox,
    process_image,
)

PREVIEW_HEIGHT = 480
DET_INTERVAL = 100
FPS_HISTORY = 100


class LatestFrame:
    """Read a camera in a background thread, keeping only the newest frame."""

    def __init__(self, idx: int):
        self.cap = cv2.VideoCapture(idx)

        if not self.cap.isOpened():
            raise IOError(f"could not open camera {idx}")

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"),
        )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print(
            f"Camera {idx}: "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
            f"@ {self.cap.get(cv2.CAP_PROP_FPS):.0f} FPS"
        )

        self.frame = None
        self.running = True

        self.thread = threading.Thread(
            target=self._loop,
            daemon=True,
        )

        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()

            self.frame = frame if ok else None

            if not ok:
                time.sleep(0.01)

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def crop_to_size(frame, width: int, height: int):
    """Center-crop to the target aspect ratio, then resize."""

    h, w = frame.shape[:2]
    target_ratio = width / height

    if w / h > target_ratio:
        crop_w = int(h * target_ratio)
        x0 = (w - crop_w) // 2
        frame = frame[:, x0:x0 + crop_w]

    else:
        crop_h = int(w / target_ratio)
        y0 = (h - crop_h) // 2
        frame = frame[y0:y0 + crop_h, :]

    return cv2.resize(
        frame,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def to_gray3(frame, width: int, height: int):
    """Crop to size and convert to 3-channel grayscale."""

    frame = crop_to_size(frame, width, height)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    return cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2BGR,
    )


def run_cameras(
    model,
    camera_indices,
    threshold: float = 0.3,
    width: int = 190,
    height: int = 120,
    window_name: str = "Pose - press q to quit",
    skip: int = 1,
):
    """Show all camera views side by side."""

    preview_size = (
        round(width * PREVIEW_HEIGHT / height),
        PREVIEW_HEIGHT,
    )

    opened = {}

    try:
        for idx in camera_indices:
            if idx not in opened:
                opened[idx] = LatestFrame(idx)

        caps = [(idx, opened[idx]) for idx in camera_indices]

        results = [None] * len(caps)

        # Independent tracking state for every view.
        states = [{} for _ in caps]

        prev_time = time.time()
        fps = 0.0
        fps_history = deque(maxlen=FPS_HISTORY)
        infer_ms = [0.0] * len(caps)
        tick = 0

        while True:
            panels = []

            # Record the displayed FPS (skip the initial 0).
            if fps > 0:
                fps_history.append(fps)

            low_fps = min(fps_history, default=0.0)

            # Snapshot once so duplicated views receive identical frames.
            frames = {
                idx: cap.frame
                for idx, cap in opened.items()
            }

            for i, (idx, _) in enumerate(caps):

                frame = frames[idx]

                if frame is None:
                    panels.append(
                        np.zeros(
                            (preview_size[1], preview_size[0], 3),
                            dtype=np.uint8,
                        )
                    )
                    continue

                img = to_gray3(frame, width, height)

                # Run inference independently for each view.
                if model is not None and (
                    results[i] is None or (tick + i) % skip == 0
                ):
                    start = time.time()

                    kpts, scores = process_image(
                        model,
                        img,
                        threshold=threshold,
                        state=states[i],
                        det_interval=DET_INTERVAL,
                    )

                    infer_ms[i] = (time.time() - start) * 1000
                    results[i] = (kpts, scores)

                if model is None:
                    out = img.copy()

                else:
                    out = img.copy()

                    # Draw bbox EVERY preview frame.
                    if states[i].get("bboxes") is not None:
                        draw_bbox(
                            out,
                            states[i]["bboxes"][0],
                        )

                    # Draw latest keypoints.
                    if results[i] is not None:
                        draw_keypoints(
                            out,
                            *results[i],
                            threshold=threshold,
                        )

                out = cv2.resize(
                    out,
                    preview_size,
                    interpolation=cv2.INTER_LINEAR,
                )

                cv2.putText(
                    out,
                    f"View {i} Cam {idx}  FPS: {fps:.1f}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

                cv2.putText(
                    out,
                    f"Low ({len(fps_history)}): {low_fps:.1f}",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

                label = (
                    "Model: off"
                    if model is None
                    else f"Model: {infer_ms[i]:.0f} ms"
                )

                cv2.putText(
                    out,
                    label,
                    (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

                panels.append(out)

            cv2.imshow(window_name, np.hstack(panels))

            if cv2.waitKey(5) & 0xFF in (ord("q"), 27):
                break

            tick += 1

            now = time.time()
            rate = 1.0 / max(now - prev_time, 1e-6)

            fps = (
                0.8 * fps + 0.2 * rate
                if fps
                else rate
            )

            prev_time = now

    finally:
        for cap in opened.values():
            cap.release()

        cv2.destroyAllWindows()


def detect_cameras(max_index: int = 10):
    """Return camera indices that open successfully."""

    found = []

    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)

        if cap.isOpened():
            ok, _ = cap.read()

            if ok:
                found.append(idx)

        cap.release()

    return found


def camera_gui(
    threshold: float = 0.3,
    skip: int = 1,
    no_model: bool = False,
):
    """Window with 3 camera dropdowns and a Start button."""

    import tkinter as tk

    found = detect_cameras()

    if not found:
        raise IOError("no cameras detected")

    root = tk.Tk()
    root.title("Select 3 Cameras")
    root.resizable(False, False)

    tk.Label(
        root,
        text="Select 3 camera devices, then click Start:",
        font=("", 11, "bold"),
    ).pack(padx=12, pady=(12, 6))

    vars_ = []

    for i in range(3):
        row = tk.Frame(root)
        row.pack(padx=12, pady=4, fill="x")

        tk.Label(
            row,
            text=f"Camera {i + 1}:",
            width=10,
            anchor="w",
        ).pack(side="left")

        var = tk.StringVar(
            value=str(found[i % len(found)])
        )

        tk.OptionMenu(
            row,
            var,
            *[str(idx) for idx in found],
        ).pack(side="left", fill="x", expand=True)

        vars_.append(var)

    def on_start():
        indices = [int(v.get()) for v in vars_]

        root.destroy()

        model = None if no_model else create_model()

        run_cameras(
            model,
            indices,
            threshold=threshold,
            skip=skip,
        )

    tk.Button(
        root,
        text="Start",
        font=("", 12, "bold"),
        command=on_start,
    ).pack(pady=(10, 12), ipadx=20, ipady=4)

    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live camera pose detection (nothing saved)."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Minimum keypoint confidence (default: 0.3)",
    )

    parser.add_argument(
        "--camera",
        type=int,
        nargs="?",
        const=0,
        default=None,
        metavar="INDEX",
        help="Camera index to duplicate 3 times, default 0",
    )

    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open a window to pick 3 cameras",
    )

    parser.add_argument(
        "--skip",
        type=int,
        default=1,
        help="Run the model every Nth frame (default: 1)",
    )

    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Show video without pose detection",
    )

    args = parser.parse_args()
    skip = max(args.skip, 1)

    if args.gui:
        camera_gui(
            threshold=args.threshold,
            skip=skip,
            no_model=args.no_model,
        )
        return

    model = None if args.no_model else create_model()
    index = args.camera if args.camera is not None else 0

    run_cameras(
        model,
        [index] * 3,
        threshold=args.threshold,
        skip=skip,
    )


if __name__ == "__main__":
    main()