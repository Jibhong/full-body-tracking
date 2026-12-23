from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

PELVIS_LEFT_HIP = 11
PELVIS_RIGHT_HIP = 12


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


class PoseDataset(Dataset):
    def __init__(self, data_dir="data"):
        self.samples = []
        data_dir = Path(data_dir)
        for seq in sorted(p for p in data_dir.iterdir() if p.is_dir()):
            if not (seq / "points2d.npz").exists():
                continue
            keypoints, scores, valid, k, c2w, joints = load_sequence(seq)
            x = make_ray_features(keypoints, scores, valid, k, c2w)

            # Pelvis centre = midpoint between left and right hip.
            pelvis = (joints[:, PELVIS_LEFT_HIP] + joints[:, PELVIS_RIGHT_HIP]) * 0.5
            target = joints - pelvis[:, None, :]

            for frame in range(len(target)):
                self.samples.append((
                    x[frame],
                    target[frame],
                    seq.name,
                    frame,
                ))

        if not self.samples:
            raise RuntimeError(f"No usable sequences found in {data_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        x, y, _, _ = self.samples[index]
        return torch.from_numpy(x), torch.from_numpy(y)
