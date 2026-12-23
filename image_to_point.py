
from __future__ import annotations

import onnxruntime as ort

ort.preload_dlls(directory="")

import cv2
import numpy as np
from rtmlib import BodyWithFeet


IDX = np.array(
    list(range(17)) + [20, 22, 24, 21, 23, 25],
    dtype=np.intp,
)

DEFAULT_THRESHOLD = 0.3
BBOX_MARGIN = 0.05
DET_INTERVAL = 100


def create_model(
    mode: str = "lightweight",
    backend: str = "onnxruntime",
    device: str = "cuda",
):
    model = BodyWithFeet(
        mode=mode,
        backend=backend,
        device=device,
    )

    print("det providers:", model.det_model.session.get_providers())
    print("pose providers:", model.pose_model.session.get_providers())

    print(
        "pose provider options:",
        model.pose_model.session.get_provider_options(),
    )

    return model


def extract_23_points(kpts, scores, person_index: int = 0):
    if kpts is None or len(kpts) == 0:
        return None, None

    idx = min(max(person_index, 0), len(kpts) - 1)

    return kpts[idx, IDX], scores[idx, IDX]


def draw_keypoints(
    img,
    kpts23,
    scores23,
    threshold: float = DEFAULT_THRESHOLD,
):
    if kpts23 is None or scores23 is None:
        return img

    for i in range(23):
        score = scores23[i]

        if score < threshold:
            continue

        x, y = kpts23[i]

        px = int(x)
        py = int(y)

        cv2.circle(
            img,
            (px, py),
            2,
            (0, 255, 0),
            -1,
        )

        cv2.putText(
            img,
            f"{score:.2f}",
            (px + 5, py - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.2,
            (0, 255, 255),
            1,
        )

    return img


def draw_bbox(img, bbox):
    if bbox is None:
        return img

    h, w = img.shape[:2]

    x1, y1, x2, y2 = np.asarray(bbox[:4]).astype(int)

    x1 = int(np.clip(x1, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    x2 = int(np.clip(x2, 0, w - 1))
    y2 = int(np.clip(y2, 0, h - 1))

    if x2 <= x1 or y2 <= y1:
        return img

    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        2,
    )

    cv2.putText(
        img,
        "TRACKING",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2,
    )

    return img


def process_image(
    model,
    img,
    threshold: float = DEFAULT_THRESHOLD,
    state: dict | None = None,
    det_interval: int = DET_INTERVAL,
):
    """
    Return (kpts23, scores23), or (None, None).

    det_interval > 0:
        YOLOX periodically detects the person.
        RTMPose runs every call.
        Expand only bbox edges that landmarks approach.
        Never shrink between YOLO detections.

    det_interval = 0:
        Disable YOLOX and use full-frame inference.
    """

    if state is None:
        state = {}

    h, w = img.shape[:2]

    if det_interval > 0:

        frame_count = state.get("frame_count", 0)

        run_detection = (
            frame_count % det_interval == 0
            or "track_bbox" not in state
        )

        # YOLOX detection
        if run_detection:

            det_result = model.det_model(img)

            if det_result is not None and len(det_result) > 0:

                det_result = np.asarray(
                    det_result,
                    dtype=np.float32,
                )

                if det_result.ndim == 1:
                    det_result = det_result.reshape(1, -1)

                # Reset tracking bounds using YOLO.
                state["track_bbox"] = det_result[0, :4].copy()

        state["frame_count"] = frame_count + 1

        if "track_bbox" not in state:
            return None, None

        bboxes = state["track_bbox"].reshape(1, 4).copy()

    else:

        bboxes = np.array(
            [[0, 0, w - 1, h - 1]],
            dtype=np.float32,
        )

        state["bboxes"] = bboxes.copy()

    # RTMPose every frame.
    kpts, scores = model.pose_model(
        img,
        bboxes=bboxes,
    )

    if kpts is None or len(kpts) == 0:
        state["bboxes"] = bboxes.copy()
        return None, None

    kpts23, scores23 = extract_23_points(kpts, scores)

    if kpts23 is None:
        state["bboxes"] = bboxes.copy()
        return None, None

    # Update tracking bounds.
    if det_interval > 0:

        valid = (
            (scores23 >= threshold)
            & np.isfinite(kpts23).all(axis=1)
        )

        if np.any(valid):

            points = kpts23[valid]

            # Landmark extremes.
            lx1 = points[:, 0].min()
            ly1 = points[:, 1].min()
            lx2 = points[:, 0].max()
            ly2 = points[:, 1].max()

            x1, y1, x2, y2 = state["track_bbox"]

            # 5% of screen dimensions.
            margin_x = w * BBOX_MARGIN
            margin_y = h * BBOX_MARGIN

            # Expand ONLY edges that landmarks approach.
            if lx1 < x1 + margin_x:
                x1 = min(x1, lx1 - margin_x)

            if ly1 < y1 + margin_y:
                y1 = min(y1, ly1 - margin_y)

            if lx2 > x2 - margin_x:
                x2 = max(x2, lx2 + margin_x)

            if ly2 > y2 - margin_y:
                y2 = max(y2, ly2 + margin_y)

            # Clip to screen.
            state["track_bbox"] = np.array(
                [
                    max(0, x1),
                    max(0, y1),
                    min(w - 1, x2),
                    min(h - 1, y2),
                ],
                dtype=np.float32,
            )

        state["bboxes"] = state["track_bbox"].reshape(1, 4).copy()

    return kpts23, scores23