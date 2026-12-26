from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

PELVIS_LEFT_HIP = 11
PELVIS_RIGHT_HIP = 12

# Measured signed dy bias (pixels, 120x190 image) of real RTMPose
# detections vs GT reprojection on the rendered `data/` set: head joints
# biased up, feet biased down (detected skeleton compressed toward the
# torso). Augmentation scales this profile per frame by U(-1, 1).
BIAS_PROFILE_DY = np.array(
    [-5.0, -5.0, -5.0, -5.0, -4.5, -3.0, -3.0, 2.0, 2.5, 5.5, 5.5,
     4.0, 4.0, 10.3, 10.3, 16.2, 15.8, 17.9, 17.4, 16.8, 17.3, 17.0, 16.8],
    dtype=np.float32,
)
# Contiguous joint groups dropped together to mimic partial-body views
# (occlusion / joint out of frame), unlike i.i.d. single-joint drops.
DROP_GROUPS = [
    list(range(0, 5)),    # head
    list(range(5, 11)),   # arms
    list(range(11, 17)),  # hips/knees/ankles
    list(range(17, 23)),  # feet
    list(range(0, 11)),   # upper body
    list(range(11, 23)),  # lower body
    [1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19],   # left side
    [2, 4, 6, 8, 10, 12, 14, 16, 20, 21, 22],  # right side
]


def load_sequence(path: Path):
    points = np.load(path / "points2d.npz")
    cameras = np.load(path / "cameras.npz")
    joints = np.load(path / "joints3d.npy").astype(np.float32)

    # Existing renderer stores Blender camera-to-world transforms.
    keypoints = points["keypoints"].astype(np.float32)  # V,T,J,2
    scores = points["scores"].astype(np.float32)        # V,T,J
    valid = points["valid"].astype(bool)                # V,T
    k = cameras["K"].astype(np.float32)                 # 3,3
    c2w = cameras["cam_to_world"].astype(np.float32)     # V,4,4

    if keypoints.ndim != 4 or keypoints.shape[-2:] != (23, 2):
        raise ValueError(f"{path}: unexpected keypoints shape {keypoints.shape}")
    if joints.shape != (keypoints.shape[1], 23, 3):
        raise ValueError(f"{path}: points/joints frame mismatch: {keypoints.shape}, {joints.shape}")

    return keypoints, scores, valid, k, c2w, joints


def make_ray_features(keypoints, scores, valid, k, c2w):
    """Convert image pixels into world-space rays using K and Blender c2w.

    Blender camera local axes: +X right, +Y up, -Z forward.
    Image pixels: +X right, +Y down.
    """
    views, frames, joints, _ = keypoints.shape
    inv_k = np.linalg.inv(k)
    centers = c2w[:, :3, 3]
    rig_center = centers.mean(axis=0)

    result = np.zeros((frames, views, joints, 7), dtype=np.float32)

    for v in range(views):
        uv1 = np.concatenate(
            [keypoints[v], np.ones((frames, joints, 1), dtype=np.float32)],
            axis=-1,
        )
        camera_rays = uv1 @ inv_k.T
        camera_rays[..., 1] *= -1.0
        camera_rays[..., 2] *= -1.0
        world_rays = camera_rays @ c2w[v, :3, :3].T
        lengths = np.linalg.norm(world_rays, axis=-1, keepdims=True)
        world_rays /= np.maximum(lengths, 1e-8)

        # Express camera origins relative to the camera-rig centre.
        origin = (centers[v] - rig_center) / 3.0
        result[:, v, :, :3] = origin
        result[:, v, :, 3:6] = world_rays
        conf = np.clip(scores[v], 0.0, 1.0)
        conf *= valid[v, :, None].astype(np.float32)
        result[:, v, :, 6] = conf

    return result


def augment_2d_frame(keypoints, scores, valid, rng: np.random.Generator):
    """Corrupt one frame (V, J, 2) like a real 2D detector.

    Isotropic Gaussian noise (sigma 1.5-10 px, vs the 1.5 px baked
    into data_direct), the measured head/feet dy-bias profile at
    random strength, global pixel jitter, confidence that falls as
    the error grows, single-joint drops, whole-group (occlusion /
    partial-body) drops, and occasional whole-view dropouts. Dropped
    joints use the existing convention: keypoint (0, 0), score 0.

    Called per sample in PoseDataset.__getitem__ so every epoch sees
    a fresh corruption; augmenting once at load time lets the model
    memorize the corrupted frames instead of learning robustness.
    """
    keypoints = keypoints.copy()
    scores = scores.copy()
    valid = valid.copy()
    views, joints, _ = keypoints.shape

    sigma = rng.uniform(1.5, 10.0)
    amp = rng.uniform(-1.0, 1.0)
    jitter = rng.uniform(-3.0, 3.0, size=2).astype(np.float32)

    for v in range(views):
        if not valid[v]:
            continue
        seen = scores[v] > 0
        if not seen.any():
            continue
        noise = rng.normal(0.0, sigma, size=(joints, 2)).astype(np.float32)
        keypoints[v] = keypoints[v] + noise + jitter
        keypoints[v, :, 1] += amp * BIAS_PROFILE_DY
        err = np.linalg.norm(noise, axis=-1) + abs(amp) * np.abs(BIAS_PROFILE_DY)

        # Confidence falls with error (real data: corr ~0 to -0.36,
        # feet systematically lower than head).
        conf = 0.78 - 0.02 * err + rng.normal(0.0, 0.06, size=joints).astype(np.float32)
        conf[17:] -= 0.08
        scores[v] = np.where(seen, np.clip(conf, 0.05, 0.95), 0.0)

        # Single-joint drops.
        drop = rng.random(joints) < 0.03
        keypoints[v, drop] = 0.0
        scores[v, drop] = 0.0

        # Group drop: a whole limb / body half missing (partial view).
        if rng.random() < 0.10:
            group = DROP_GROUPS[rng.integers(len(DROP_GROUPS))]
            keypoints[v, group] = 0.0
            scores[v, group] = 0.0

    # Whole-view dropout (detector failed on this camera).
    for v in range(views):
        if rng.random() < 0.02:
            keypoints[v] = 0.0
            scores[v] = 0.0
            valid[v] = False

    return keypoints, scores, valid


def augment_2d(keypoints, scores, valid, rng: np.random.Generator):
    """Batch version of augment_2d_frame (V, T, J) for offline tests."""
    for t in range(keypoints.shape[1]):
        keypoints[:, t], scores[:, t], valid[:, t] = augment_2d_frame(
            keypoints[:, t], scores[:, t], valid[:, t], rng)
    return keypoints, scores, valid


def split_sequences(data_dir: Path, val_frac: float, seed: int):
    """Deterministic train/val split by sequence (never by frame)."""
    seqs = sorted(p for p in data_dir.iterdir() if p.is_dir() and (p / "points2d.npz").exists())
    if len(seqs) < 2 or val_frac <= 0:
        return seqs, []
    n_val = max(1, int(round(len(seqs) * val_frac)))
    n_val = min(n_val, len(seqs) - 1)
    order = np.random.default_rng(seed).permutation(len(seqs))
    val = [seqs[i] for i in order[:n_val]]
    train = [seqs[i] for i in order[n_val:]]
    return train, val


class PoseDataset(Dataset):
    """Raw sequences, with ray features (and augmentation) built per sample.

    Augmenting in __getitem__ gives every epoch a fresh corruption of
    each frame; precomputing augmented features once made the model
    memorize the fixed corruptions (train loss fell while validation
    stalled). Validation uses augment=False for the clean set and
    augment=True for the realistic-noise set used for selection.
    """

    def __init__(self, data_dir="data", split="train", val_frac=0.1,
                 augment=True, seed=42):
        self.split = split
        self.augment = augment
        self.rng = np.random.default_rng(seed if split == "train" else seed + 1)
        data_dir = Path(data_dir)
        train_seqs, val_seqs = split_sequences(data_dir, val_frac, seed)
        seqs = val_seqs if split == "val" else train_seqs
        if not seqs:
            raise RuntimeError(f"No {split} sequences found in {data_dir}")

        self.sequences = []
        self.index = []  # (sequence position, frame)
        for seq in seqs:
            keypoints, scores, valid, k, c2w, joints = load_sequence(seq)
            centers = c2w[:, :3, 3]
            # Pelvis centre = midpoint between left and right hip.
            pelvis = (joints[:, PELVIS_LEFT_HIP] + joints[:, PELVIS_RIGHT_HIP]) * 0.5
            self.sequences.append({
                "keypoints": keypoints, "scores": scores, "valid": valid,
                "inv_k": np.linalg.inv(k).astype(np.float32),
                "rot": c2w[:, :3, :3],
                "origin": (centers - centers.mean(axis=0)) / 3.0,
                "target": joints - pelvis[:, None, :],
            })
            self.index.extend((len(self.sequences) - 1, t) for t in range(len(joints)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        pos, t = self.index[index]
        seq = self.sequences[pos]
        kp = seq["keypoints"][:, t]
        sc = seq["scores"][:, t]
        vd = seq["valid"][:, t]
        if self.augment:
            kp, sc, vd = augment_2d_frame(kp, sc, vd, self.rng)

        views, joints, _ = kp.shape
        x = np.zeros((views, joints, 7), dtype=np.float32)
        uv1 = np.concatenate(
            [kp, np.ones((views, joints, 1), dtype=np.float32)], axis=-1)
        rays = uv1 @ seq["inv_k"].T
        rays[..., 1] *= -1.0
        rays[..., 2] *= -1.0
        for v in range(views):
            world = rays[v] @ seq["rot"][v].T
            world /= np.maximum(np.linalg.norm(world, axis=-1, keepdims=True), 1e-8)
            x[v, :, :3] = seq["origin"][v]
            x[v, :, 3:6] = world
            x[v, :, 6] = np.clip(sc[v], 0.0, 1.0) * vd[v]
        return torch.from_numpy(x), torch.from_numpy(seq["target"][t])
