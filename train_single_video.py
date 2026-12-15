import argparse
import json
import random
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from tqdm import tqdm

from migs_phase_recognition.model import SurgicalPhaseRecognizer


class SingleVideoDataset(Dataset):
    def __init__(self, video_path, annotations, clip_frames, frame_stride, image_size, training):
        self.video_path = str(video_path)
        self.clip_frames = clip_frames
        self.frame_stride = frame_stride
        self.training = training
        self.classes = [
            "Carbachol injection",
            "OVDs injection",
            "Gonioscopy",
            "Goniotomy",
            "OVDs irrigation/aspiration",
            "Would closure",
            "Corneal incision by 3.2 mm keratome",
            "Corneal incision by 15 degree keratome",
        ]
        self.label_to_index = {label_id: index for index, label_id in enumerate(range(8))}
        self.segments = [
            (
                int(segment["segment(frames)"][0]),
                int(segment["segment(frames)"][1]),
                int(segment["label_id"]),
            )
            for segment in annotations["annotations"]
        ]

        split = int(len(self.segments) * 0.75)
        selected = self.segments[:split] if training else self.segments[split:]
        self.samples = []
        for start, end, label_id in selected:
            for center in range(start, end + 1, max(1, (end - start) // 3)):
                self.samples.append((center, label_id))
                if (training and len(self.samples) >= 24) or (
                    not training and len(self.samples) >= 8
                ):
                    break

        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Resize((image_size, image_size), antialias=True),
                v2.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        center, label_id = self.samples[index]
        radius = (self.clip_frames - 1) * self.frame_stride // 2
        clip_start = max(0, center - radius)
        indices = [clip_start + offset * self.frame_stride for offset in range(self.clip_frames)]

        capture = cv2.VideoCapture(self.video_path)
        frames = []
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f"Could not read frame {frame_index}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(self.transform(rgb))
        capture.release()

        clip = torch.stack(frames).permute(1, 0, 2, 3)
        return clip, self.label_to_index[label_id]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="Task I annotation.json")
    parser.add_argument("--video", default=r"D:\MIGS\videos\16.mp4")
    parser.add_argument("--checkpoint", default="checkpoints/single-video-16.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--clip-frames", type=int, default=8)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    return parser


def main():
    args = parse_args().parse_args()
    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cpu")

    with open(args.annotations, "r", encoding="utf-8") as handle:
        annotations = json.load(handle)["16"]

    train_set = SingleVideoDataset(
        args.video,
        annotations,
        args.clip_frames,
        args.frame_stride,
        args.image_size,
        True,
    )
    val_set = SingleVideoDataset(
        args.video,
        annotations,
        args.clip_frames,
        args.frame_stride,
        args.image_size,
        False,
    )
    train_loader = DataLoader(train_set, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=2, shuffle=False)

    model = SurgicalPhaseRecognizer(
        num_classes=8,
        clip_frames=args.clip_frames,
        pretrained=True,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for epoch in range(args.epochs):
        model.train()
        correct = 0
        total = 0
        for clips, labels in tqdm(train_loader, desc=f"video 16 train {epoch + 1}/{args.epochs}"):
            clips = clips.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(clips)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(dim=1) == labels).sum())
            total += len(labels)
        print(f"train_accuracy={correct / total:.4f}")

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for clips, labels in tqdm(val_loader, desc="video 16 validation"):
                logits = model(clips)
                correct += int((logits.argmax(dim=1) == labels).sum())
                total += len(labels)
        print(f"validation_accuracy={correct / total if total else 0:.4f}")

    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": train_set.classes,
            "clip_frames": args.clip_frames,
            "frame_stride": args.frame_stride,
            "image_size": args.image_size,
        },
        checkpoint,
    )
    print(f"checkpoint={checkpoint}")


if __name__ == "__main__":
    main()
