
"""
Generate 2D keypoint data next to every image and aggregate it per sequence.

Output:
    data/<sequence>/view0/000000.npy
    data/<sequence>/view1/000000.npy
    data/<sequence>/view2/000000.npy
    data/<sequence>/points2d.npz

Each per-image .npy:
    float32, shape (23, 3): x, y, score

points2d.npz:
    keypoints: (V, T, 23, 2)
    scores:    (V, T, 23)
    valid:     (V, T)

Usage:
    python generate_points.py
    python generate_points.py --data data --device cuda
    python generate_points.py --data data --device cpu
"""

from __future__ import annotations

import argparse
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from image_to_point import (
    DET_INTERVAL,
    create_model,
    draw_bbox,
    draw_keypoints,
    process_image,
)


def natural_key(path: Path):
    return [
        int(s) if s.isdigit() else s
        for s in re.split(r"(\d+)", path.name)
    ]


def read_ahead(paths, pool, depth: int = 16):
    """Decode images in background threads while preserving order."""
    pending = deque()

    for path in paths:
        pending.append((
            path,
            pool.submit(cv2.imread, str(path), cv2.IMREAD_COLOR),
        ))

        if len(pending) >= depth:
            p, future = pending.popleft()
            yield p, future.result()

    while pending:
        p, future = pending.popleft()
        yield p, future.result()


def aggregate_sequence(seq: Path, views, files):
    """Combine individual per-image predictions into points2d.npz."""

    all_points = []

    for view, view_files in zip(views, files):
        outputs = [f.with_suffix(".npy") for f in view_files]
        view_points = []

        for output in outputs:
            if not output.exists():
                raise RuntimeError(
                    f"Missing prediction file: {output}"
                )

            points = np.load(output).astype(np.float32)

            if points.shape != (23, 3):
                raise RuntimeError(
                    f"Invalid prediction shape in {output}: "
                    f"{points.shape}, expected (23, 3)"
                )

            view_points.append(points)

        all_points.append(np.stack(view_points, axis=0))

    # V,T,23,3
    all_points = np.stack(all_points, axis=0).astype(np.float32)

    keypoints = all_points[..., :2]
    scores = all_points[..., 2]

    # A view/frame is valid if at least one joint has a positive score.
    valid = np.any(scores > 0, axis=-1)

    output_path = seq / "points2d.npz"

    np.savez_compressed(
        output_path,
        keypoints=keypoints,
        scores=scores,
        valid=valid,
    )

    print(
        f"  Saved {output_path.name}: "
        f"keypoints={keypoints.shape}, "
        f"scores={scores.shape}, "
        f"valid={valid.shape}"
    )


def process_sequence(model, seq: Path, args, pool):
    views = sorted(
        (
            d for d in seq.iterdir()
            if d.is_dir() and d.name.startswith("view")
        ),
        key=natural_key,
    )

    if not views:
        raise RuntimeError("no view folders")

    files = [
        sorted(v.glob("*.png"), key=natural_key)
        for v in views
    ]

    names = [f.name for f in files[0]]

    if not names:
        raise RuntimeError(f"no png files in {views[0].name}")

    # Every view must contain exactly the same frames.
    for view, view_files in zip(views, files):
        if [f.name for f in view_files] != names:
            raise RuntimeError(
                f"{view.name} frames differ from {views[0].name}"
            )

    joints_path = seq / "joints3d.npy"

    if joints_path.exists():
        n_joints = len(np.load(joints_path, mmap_mode="r"))

        if n_joints != len(names):
            raise RuntimeError(
                f"joints3d.npy has {n_joints} frames, "
                f"views have {len(names)}"
            )
    else:
        print(f"  warning: {seq.name} has no joints3d.npy")

    # Generate predictions for each view.
    for v, view in enumerate(views):
        outputs = [
            f.with_suffix(".npy")
            for f in files[v]
        ]

        if not args.overwrite and all(o.exists() for o in outputs):
            print(f"  {view.name}: predictions already exist, skipped")
            continue

        # New tracker for each camera.
        state = {}
        detected = 0

        for i, (path, img) in enumerate(
            read_ahead(files[v], pool)
        ):
            if img is None:
                raise RuntimeError(f"cannot read {path}")

            kpts23, scores23 = process_image(
                model,
                img,
                state=state,
                det_interval=args.det_interval,
            )

            points = np.zeros((23, 3), dtype=np.float32)

            if kpts23 is not None:
                points[:, :2] = kpts23
                points[:, 2] = scores23
                detected += 1

            np.save(outputs[i], points)

            if args.preview and i % args.preview == 0:
                vis = draw_keypoints(
                    img.copy(),
                    kpts23,
                    scores23,
                )
                vis = draw_bbox(
                    vis,
                    state.get("track_bbox"),
                )

                preview_dir = (
                    Path(args.preview_dir)
                    / seq.name
                    / view.name
                )

                preview_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                cv2.imwrite(
                    str(preview_dir / path.name),
                    vis,
                )

        print(
            f"  {view.name}: "
            f"{detected}/{len(names)} frames detected"
        )

    # Always aggregate, even if every individual prediction was skipped.
    aggregate_sequence(seq, views, files)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data",
        type=Path,
    )

    parser.add_argument(
        "--mode",
        default="lightweight",
        choices=[
            "lightweight",
            "balanced",
            "performance",
        ],
    )

    parser.add_argument(
        "--device",
        default="cuda",
    )

    parser.add_argument(
        "--det-interval",
        type=int,
        default=DET_INTERVAL,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--preview",
        type=int,
        default=0,
        help="save an overlay image every N frames",
    )

    parser.add_argument(
        "--preview-dir",
        default="preview",
    )

    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"data directory does not exist: {args.data}"
        )

    sequences = sorted(
        (
            d for d in args.data.iterdir()
            if d.is_dir()
        ),
        key=natural_key,
    )

    if not sequences:
        raise SystemExit(
            f"no sequence folders in {args.data}"
        )

    model = create_model(
        mode=args.mode,
        device=args.device,
    )

    # Ensure CUDA is actually being used.
    if args.device == "cuda":
        for m in (model.det_model, model.pose_model):
            if (
                "CUDAExecutionProvider"
                not in m.session.get_providers()
            ):
                raise SystemExit(
                    "CUDA is not active. Fix it or pass --device cpu."
                )

    failed = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, seq in enumerate(sequences, 1):
            print(
                f"\n[{n}/{len(sequences)}] {seq.name}",
                flush=True,
            )

            try:
                process_sequence(
                    model,
                    seq,
                    args,
                    pool,
                )

            except Exception as e:
                print(f"  FAILED: {e}")
                failed.append((seq.name, str(e)))

    print(
        f"\ndone, {len(failed)} failed"
    )

    for name, error in failed:
        print(f"  {name}: {error}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
