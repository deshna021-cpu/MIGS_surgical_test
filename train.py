import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from migs_phase_recognition.dataset import MIGSPhaseDataset
from migs_phase_recognition.model import SurgicalPhaseRecognizer


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy(logits, labels):
    return (logits.argmax(dim=1) == labels).float().mean().item()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="Task I annotation.json")
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip-frames", type=int, default=8)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = MIGSPhaseDataset(
        args.annotations,
        args.video_dir,
        "training",
        clip_frames=args.clip_frames,
        frame_stride=args.frame_stride,
        image_size=args.image_size,
        train=True,
    )
    val_set = MIGSPhaseDataset(
        args.annotations,
        args.video_dir,
        "validation",
        clip_frames=args.clip_frames,
        frame_stride=args.frame_stride,
        image_size=args.image_size,
    )

    sampler = WeightedRandomSampler(
        train_set.class_weights(),
        num_samples=len(train_set),
        replacement=True,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = SurgicalPhaseRecognizer(
        len(train_set.classes),
        clip_frames=args.clip_frames,
        pretrained=not args.no_pretrained,
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        for frames, labels in tqdm(
            train_loader, desc=f"train {epoch + 1}/{args.epochs}"
        ):
            frames = frames.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                logits = model(frames)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            train_acc += accuracy(logits, labels)

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for frames, labels in tqdm(
                val_loader, desc=f"val {epoch + 1}/{args.epochs}"
            ):
                frames = frames.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(frames)
                val_loss += criterion(logits, labels).item()
                val_acc += accuracy(logits, labels)

        train_loss /= len(train_loader)
        train_acc /= len(train_loader)
        val_loss /= len(val_loader)
        val_acc /= len(val_loader)
        scheduler.step()
        print(
            f"epoch={epoch + 1} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": train_set.classes,
                    "clip_frames": args.clip_frames,
                    "frame_stride": args.frame_stride,
                    "image_size": args.image_size,
                },
                checkpoint_dir / "best.pt",
            )


if __name__ == "__main__":
    main()
