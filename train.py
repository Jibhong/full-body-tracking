from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import PoseDataset, load_sequence, make_ray_features, PELVIS_LEFT_HIP, PELVIS_RIGHT_HIP
from model import MultiViewPoseNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="checkpoints/best_model.pth")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(args.device)
    dataset = PoseDataset(args.data)
    loader = DataLoader(dataset, batch_size=min(args.batch_size, len(dataset)),
                        shuffle=True, drop_last=False)

    model = MultiViewPoseNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.03)

    print(f"Samples: {len(dataset)}")
    print(f"Device: {device}")

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0

        for batch_idx, (x, y) in enumerate(loader, 1):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn(pred, y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss.item() * len(x)

            samples_done = min(batch_idx * args.batch_size, len(dataset))
            progress = samples_done / len(dataset) * 100

            print(
                f"\rEpoch {epoch}/{args.epochs} "
                f"[{samples_done}/{len(dataset)}] "
                f"{progress:6.2f}% "
                f"Loss: {loss.item():.6f}",
                end="",
                flush=True
            )

        scheduler.step()
        mean_loss = total / len(dataset)

        if mean_loss < best:
            best = mean_loss
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "loss": best,
                "num_joints": 23,
                "coordinate_mode": "pelvis_centered_world_axes_metres",
            }, args.out)

        print(
            f" | Train: {mean_loss:.6f} "
            f"| Best: {best:.6f} "
            f"| LR: {scheduler.get_last_lr()[0]:.7f}"
        )
    
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
