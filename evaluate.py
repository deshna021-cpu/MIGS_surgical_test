import argparse
import json

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from migs_phase_recognition.dataset import MIGSPhaseDataset
from migs_phase_recognition.model import SurgicalPhaseRecognizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="Task I annotation.json")
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["training", "validation", "testing"], default="testing")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="evaluation.json")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    dataset = MIGSPhaseDataset(
        args.annotations,
        args.video_dir,
        args.split,
        clip_frames=checkpoint["clip_frames"],
        frame_stride=checkpoint["frame_stride"],
        image_size=checkpoint["image_size"],
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = SurgicalPhaseRecognizer(
        len(checkpoint["classes"]),
        clip_frames=checkpoint["clip_frames"],
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    confusion = torch.zeros(
        len(checkpoint["classes"]), len(checkpoint["classes"]), dtype=torch.int64
    )
    with torch.no_grad():
        for frames, labels in tqdm(loader, desc=f"evaluate {args.split}"):
            frames = frames.to(device, non_blocking=True)
            predictions = model(frames).argmax(dim=1).cpu()
            for actual, predicted in zip(labels, predictions):
                confusion[actual, predicted] += 1

    correct = int(confusion.diag().sum())
    total = int(confusion.sum())
    result = {
        "split": args.split,
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "classes": checkpoint["classes"],
        "confusion_matrix": confusion.tolist(),
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
