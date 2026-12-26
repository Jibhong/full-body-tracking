"""Classical multi-view triangulation of 2D pose detections.

Alternative to the learned MultiViewPoseNet in visualize.py: each joint
is recovered directly from its 2D detections by finding the 3D point
closest to the camera rays cast through the detected pixels. No
checkpoint is involved; only the 2D pose model (RTMPose) and the camera
calibration (``cameras.npz``) are needed.

Geometry convention (same as ``dataset.make_ray_features`` and
``visualize.make_live_ray_features``): ``cam_to_world`` transforms are
in OpenGL axes -- camera +X right, +Y up, looking along -Z. A pixel
``(u, v)`` back-projects to the world ray

    d = R @ ((u - cx) / fx, -(v - cy) / fy, -1),   o = t

where ``R, t`` are the rotation and translation of ``cam_to_world``.
``K`` must be expressed in the same pixel coordinates as the
keypoints (e.g. the per-view adjusted intrinsics of live mode, or the
sequence ``K`` for the stored view images).
"""

from __future__ import annotations

import numpy as np

NUM_JOINTS = 23
PELVIS_LEFT_HIP = 11
PELVIS_RIGHT_HIP = 12


def rays_from_keypoints(keypoints, Ks, c2w):
    """World-space ray origin/direction for every view and joint.

    Args:
        keypoints: (V, J, 2) pixels, or (V, T, J, 2) -- trailing frame
            axis is handled by ``triangulate_pose`` instead.
        Ks: (V, 3, 3) intrinsics per view.
        c2w: (V, 4, 4) camera-to-world transforms.

    Returns:
        origins: (V, J, 3) camera centres in world coordinates.
        dirs:    (V, J, 3) unit ray directions in world coordinates.
    """
    keypoints = np.asarray(keypoints, dtype=np.float64)
    Ks = np.asarray(Ks, dtype=np.float64)
    c2w = np.asarray(c2w, dtype=np.float64)
    views, joints, _ = keypoints.shape

    uv1 = np.concatenate(
        [keypoints, np.ones((views, joints, 1))], axis=-1
    )
    rays = np.empty((views, joints, 3))
    origins = np.empty((views, joints, 3))
    for v in range(views):
        camera_rays = uv1[v] @ np.linalg.inv(Ks[v]).T
        camera_rays[..., 1] *= -1.0  # image +y down -> OpenGL +y up
        camera_rays[..., 2] *= -1.0  # image forward -> OpenGL -Z
        world = camera_rays @ c2w[v, :3, :3].T
        world /= np.maximum(np.linalg.norm(world, axis=-1, keepdims=True), 1e-12)
        rays[v] = world
        origins[v] = c2w[v, :3, 3]
    return origins, rays


def project_point(point, K, c2w):
    """Project a world point to pixels; returns (u, v) or NaN if behind."""
    point = np.asarray(point, dtype=np.float64)
    cam = c2w[:3, :3].T @ (point - c2w[:3, 3])
    if cam[2] >= -1e-12:  # at/behind the camera plane
        return np.array([np.nan, np.nan])
    return np.array([
        K[0, 0] * cam[0] / -cam[2] + K[0, 2],
        K[1, 1] * cam[1] / cam[2] + K[1, 2],
    ])


def _closest_point_to_rays(origins, dirs, weights):
    """Weighted least-squares point closest to a set of rays.

    Solves ``min sum_i w_i ||(I - d_i d_i^T)(X - o_i)||^2`` -- the
    distance from X to each ray, weighted by detection confidence.
    """
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for origin, direction, w in zip(origins, dirs, weights):
        P = np.eye(3) - np.outer(direction, direction)
        A += w * P
        b += w * (P @ origin)
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None


def triangulate_joint(origins, dirs, weights, Ks=None, c2w=None,
                      observations=None, max_reproj_px=5.0):
    """Triangulate one joint from >=2 views.

    Args:
        origins, dirs, weights: arrays of shape (n_views, 3) and
            (n_views,) for this joint only.
        Ks, c2w, observations: (n_views, 3, 3) intrinsics, (n_views,
            4, 4) camera-to-world transforms, and (n_views, 2) pixels
            used for outlier rejection. When omitted, no rejection is
            performed.
        max_reproj_px: a view whose reprojection error exceeds this is
            dropped and the joint re-triangulated (never below two
            views). Guards against one bad detection.

    Returns:
        (point, mean_reproj_px over the views kept) or (None, inf)
        if fewer than 2 views are available.
    """
    origins = np.asarray(origins, dtype=np.float64)
    dirs = np.asarray(dirs, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(origins) < 2:
        return None, np.inf

    reject = Ks is not None and c2w is not None and observations is not None
    keep = np.ones(len(origins), dtype=bool)
    point = None
    mean_err = 0.0
    while True:
        point = _closest_point_to_rays(
            origins[keep], dirs[keep], weights[keep])
        if point is None:
            return None, np.inf
        if not reject or keep.sum() <= 2:
            break
        errs = []
        for i in np.where(keep)[0]:
            projected = project_point(point, Ks[i], c2w[i])
            errs.append(np.linalg.norm(projected - observations[i])
                        if np.isfinite(projected).all() else np.inf)
        worst = int(np.argmax(errs))
        if errs[worst] <= max_reproj_px:
            mean_err = float(np.mean(errs))
            break
        keep[np.where(keep)[0][worst]] = False
    return point, mean_err


def triangulate_pose(keypoints, scores, valid, Ks, c2w,
                     threshold=0.3, max_reproj_px=5.0):
    """Triangulate all joints of one frame.

    Args:
        keypoints: (V, J, 2) pixels for a single frame.
        scores:   (V, J) detection confidences.
        valid:    (V,) or (V, 1) whether each view produced detections.
        Ks:       (V, 3, 3) intrinsics per view (pixel coords of
                  ``keypoints``).
        c2w:      (V, 4, 4) camera-to-world transforms.
        threshold: minimum score for a detection to cast a ray.

    Returns:
        points: (J, 3) world coordinates; NaN rows for joints seen in
            fewer than two views.
        ok:     (J,) bool -- True where a point was triangulated.
    """
    keypoints = np.asarray(keypoints, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    Ks = np.asarray(Ks, dtype=np.float64)
    c2w = np.asarray(c2w, dtype=np.float64)
    views, joints, _ = keypoints.shape

    origins, dirs = rays_from_keypoints(keypoints, Ks, c2w)

    usable = valid[:, None] & np.isfinite(keypoints).all(axis=-1) \
        & (scores >= threshold) & (scores > 0.0)

    points = np.full((joints, 3), np.nan)
    ok = np.zeros(joints, dtype=bool)
    for j in range(joints):
        sel = usable[:, j]
        if sel.sum() < 2:
            continue
        point, _ = triangulate_joint(
            origins[sel, j], dirs[sel, j], scores[sel, j].clip(min=1e-6),
            Ks=Ks[sel], c2w=c2w[sel], observations=keypoints[sel, j],
            max_reproj_px=max_reproj_px)
        if point is not None and np.isfinite(point).all():
            points[j] = point
            ok[j] = True
    return points, ok


def pelvis_center(points, ok=None):
    """Shift world points so the pelvis (hip midpoint) is at the origin.

    Uses both hips when available, a single hip otherwise, and leaves
    the points untouched when neither hip was triangulated. NaN rows are
    preserved. Mirrors the model target convention in ``dataset.py``.
    """
    points = np.asarray(points, dtype=np.float64)
    if ok is None:
        ok = np.isfinite(points).all(axis=1)
    hips = [h for h in (PELVIS_LEFT_HIP, PELVIS_RIGHT_HIP) if ok[h]]
    if not hips:
        return points.copy()
    center = points[hips].mean(axis=0)
    return points - center


def triangulate_sequence(keypoints, scores, valid, Ks, c2w,
                         threshold=0.3, max_reproj_px=5.0,
                         center=True):
    """Triangulate every frame of a (V, T, J, 2) keypoint stack.

    Returns (points (T, J, 3), ok (T, J)) in world coordinates,
    pelvis-centred by default (NaN rows for joints seen in <2 views).
    """
    keypoints = np.asarray(keypoints)
    scores = np.asarray(scores)
    valid = np.asarray(valid, dtype=bool)
    frames = keypoints.shape[1]
    points = np.full((frames, NUM_JOINTS, 3), np.nan)
    ok = np.zeros((frames, NUM_JOINTS), dtype=bool)
    for t in range(frames):
        pts, frame_ok = triangulate_pose(
            keypoints[:, t], scores[:, t], valid[:, t], Ks, c2w,
            threshold=threshold, max_reproj_px=max_reproj_px)
        if center:
            pts = pelvis_center(pts, frame_ok)
        points[t] = pts
        ok[t] = frame_ok
    return points, ok
