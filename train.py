from __future__ import annotations

import argparse
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import PoseDataset
from model import MultiViewPoseNet


def evaluate(model, loader, loss_fn, device):
    """Return (mean loss, MPJPE in metres) on a loader, model in eval mode."""
    model.eval()
    total_loss, total_err = 0.0, 0.0
    count = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            total_loss += loss_fn(pred, y).item() * len(x)
            total_err += (pred - y).norm(dim=-1).sum().item()
            count += len(x) * y.shape[1]
    return total_loss / max(1, len(loader.dataset)), total_err / max(1, count)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best,
                    val_loss, val_mpjpe, args):
    """Save a best-checkpoint that is also resumable.

    The legacy keys ("model", "epoch", "loss", ...) are kept for
    visualize.py and old resume files. Optimizer/scheduler/RNG state is
    added so --resume can continue the run instead of restarting Adam
    and the cosine LR schedule from scratch; since this is only called
    when the score improves, that state is exactly at `epoch`.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "epoch": epoch,
        "loss": best,
        "best": best,
        "val_loss": val_loss,
        "val_mpjpe_m": val_mpjpe,
        "augmented": not args.no_augment,
        "num_joints": 23,
        "coordinate_mode": "pelvis_centered_world_axes_metres",
        "total_epochs": args.epochs,
        "config": {
            "data": args.data,
            "val_frac": args.val_frac,
            "augmented": not args.no_augment,
            "lr": args.lr,
        },
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }, path)


def resume_from_checkpoint(path, model, optimizer, scheduler, args, device):
    """Load a checkpoint into model/optimizer/scheduler.

    Returns (start_epoch, best). Weights, epoch and best are always
    restored (restoring best matters: resetting it to inf would let the
    first resumed epoch overwrite a better checkpoint). Optimizer and
    scheduler state are restored when present and compatible with the
    current --epochs/--lr; otherwise the scheduler is fast-forwarded by
    the saved epoch so the LR continues the cosine schedule instead
    of restarting at --lr, which would unlearn a late checkpoint.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state, meta = ckpt["model"], ckpt
    else:  # legacy raw state_dict
        state, meta = ckpt, {}

    if meta.get("num_joints") is not None and meta["num_joints"] != 23:
        raise ValueError(f"{path}: num_joints={meta['num_joints']} != 23")
    if meta.get("coordinate_mode") not in (
            None, "pelvis_centered_world_axes_metres"):
        raise ValueError(
            f"{path}: coordinate_mode={meta['coordinate_mode']!r} unsupported")
    model.load_state_dict(state)

    start_epoch = int(meta.get("epoch") or 0)
    best = meta.get("loss", meta.get("val_loss"))
    best = float(best) if best is not None else float("inf")

    config = meta.get("config") or {}
    saved_augmented = config.get(
        "augmented", meta.get("augmented"))
    if config and (config.get("data") != args.data
                   or config.get("val_frac") != args.val_frac
                   or saved_augmented != (not args.no_augment)):
        print(f"Warning: resuming {path} trained on different data/"
              f"augmentation/val split; 'best' is not comparable. "
              f"Use --reset-best to select on the new metric.")
    elif saved_augmented is not None and saved_augmented != (not args.no_augment):
        print(f"Warning: resuming {path} trained with augmented="
              f"{saved_augmented}, current run uses {not args.no_augment}; "
              f"'best' is not comparable. Use --reset-best to select on "
              f"the new metric.")

    restored_optimizer = "optimizer" in meta
    if restored_optimizer:
        optimizer.load_state_dict(meta["optimizer"])

    sched_state = meta.get("scheduler") or {}
    base_lrs = sched_state.get("base_lrs") or []
    if (sched_state.get("T_max") == args.epochs and len(base_lrs) == 1
            and abs(base_lrs[0] - args.lr) < 1e-12):
        scheduler.load_state_dict(sched_state)
        print(f"Resumed {path}: epoch {start_epoch}, best {best:.6f}, "
              f"optimizer+scheduler restored.")
    else:
        # Scheduler incompatible (or absent, e.g. old checkpoint):
        # rebuild its position under the current --epochs/--lr.
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        for _ in range(start_epoch):
            scheduler.step()
        if not restored_optimizer:
            print(f"Resumed {path}: epoch {start_epoch}, best {best:.6f}, "
                  f"weights only (no optimizer/scheduler state in "
                  f"checkpoint); Adam moments reset, LR schedule "
                  f"fast-forwarded to epoch {start_epoch}.")
        else:
            print(f"Resumed {path}: epoch {start_epoch}, best {best:.6f}, "
                  f"optimizer restored, LR schedule rebuilt for "
                  f"--epochs {args.epochs} / --lr {args.lr}.")

    rng = meta.get("rng") or {}
    try:
        if "torch" in rng:
            torch.set_rng_state(rng["torch"])
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "python" in rng:
            random.setstate(rng["python"])
    except Exception as exc:  # RNG restore is best-effort only
        print(f"Warning: could not restore RNG state ({exc})")

    return start_epoch, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="checkpoints/best_model.pth")
    parser.add_argument("--val-frac", type=float, default=0.1,
                        help="fraction of sequences held out for validation (by sequence, not frame)")
    parser.add_argument("--no-augment", action="store_true",
                        help="disable realistic detector-noise augmentation on the training split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", nargs="?", const="__out__",
                         default=None, metavar="PATH",
                         help="continue from a best checkpoint: weights, "
                              "epoch, best score, and optimizer/scheduler "
                              "state when available. Bare --resume uses "
                              "--out; pass a path to resume from another "
                              "checkpoint, e.g. --resume "
                              "checkpoints/best_model.pth")
    parser.add_argument("--reset-best", action="store_true",
                        help="with --resume, discard the saved best score "
                             "so selection restarts from inf (use when "
                             "switching data/augmentation)")
    args = parser.parse_args()
    if args.resume == "__out__":
        args.resume = args.out

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    train_ds = PoseDataset(args.data, split="train", val_frac=args.val_frac,
                           augment=not args.no_augment, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)),
                              shuffle=True, drop_last=False)

    val_clean = val_noisy = None
    try:
        clean_ds = PoseDataset(args.data, split="val", val_frac=args.val_frac,
                               augment=False, seed=args.seed)
        val_clean = DataLoader(clean_ds, batch_size=min(args.batch_size, len(clean_ds)),
                               shuffle=False, drop_last=False)
        # Selection metric: realistic-noise validation (fresh corruption
        # per epoch), matching live conditions. Clean val only reports.
        noisy_ds = PoseDataset(args.data, split="val", val_frac=args.val_frac,
                               augment=True, seed=args.seed)
        val_noisy = DataLoader(noisy_ds, batch_size=min(args.batch_size, len(noisy_ds)),
                               shuffle=False, drop_last=False)
    except RuntimeError as exc:
        print(f"No validation split ({exc}); selecting checkpoint on training loss.")

    model = MultiViewPoseNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.03)

    print(f"Train samples: {len(train_ds)} (augment={not args.no_augment})")
    print(f"Val samples:   {len(val_clean.dataset) if val_clean else 0}")
    print(f"Device: {device}")

    start_epoch, best = 0, float("inf")
    if args.resume:
        start_epoch, best = resume_from_checkpoint(
            args.resume, model, optimizer, scheduler, args, device)
        if args.reset_best:
            best = float("inf")
            print("Best score reset (--reset-best).")
    if start_epoch >= args.epochs:
        print(f"Checkpoint already at epoch {start_epoch}/{args.epochs}; "
              f"nothing to train. Increase --epochs to continue.")
        return

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        total = 0.0

        for batch_idx, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn(pred, y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss.item() * len(x)

            samples_done = min(batch_idx * args.batch_size, len(train_ds))
            progress = samples_done / len(train_ds) * 100

            print(
                f"\rEpoch {epoch}/{args.epochs} "
                f"[{samples_done}/{len(train_ds)}] "
                f"{progress:6.2f}% "
                f"Loss: {loss.item():.6f}",
                end="",
                flush=True
            )

        scheduler.step()
        train_loss = total / len(train_ds)

        if val_noisy is not None:
            noisy_loss, noisy_mpjpe = evaluate(model, val_noisy, loss_fn, device)
            clean_loss, clean_mpjpe = evaluate(model, val_clean, loss_fn, device)
            score = noisy_loss
            metric = (f"ValNoisy: {noisy_loss:.6f} MPJPE: {noisy_mpjpe * 1000:.1f} mm "
                      f"| ValClean MPJPE: {clean_mpjpe * 1000:.1f} mm")
            val_loss, val_mpjpe = noisy_loss, noisy_mpjpe
        else:
            val_loss, val_mpjpe = train_loss, None
            score, metric = train_loss, f"Train: {train_loss:.6f}"

        if score < best:
            best = score
            save_checkpoint(args.out, model, optimizer, scheduler,
                             epoch, best, val_loss, val_mpjpe, args)

        print(
            f" | {metric} "
            f"| Best: {best:.6f} "
            f"| LR: {scheduler.get_last_lr()[0]:.7f}"
        )

    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
