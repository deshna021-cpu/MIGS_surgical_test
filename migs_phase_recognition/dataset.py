import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


def build_phase_catalog(annotation_data):
    return {
        label_id: name
        for label_id, name in sorted(
            {
                (segment["label_id"], segment["label"])
                for video in annotation_data.values()
                for segment in video["annotations"]
            }
        )
    }


class MIGSPhaseDataset(Dataset):
    def __init__(
        self,
        annotations_path,
        video_dir,
        split,
        clip_frames=8,
        frame_stride=2,
        image_size=224,
        train=False,
    ):
        with open(annotations_path, "r", encoding="utf-8") as handle:
            annotations = json.load(handle)

        self.video_dir = Path(video_dir)
        self.catalog = build_phase_catalog(annotations)
        self.label_to_index = {
            label_id: index for index, label_id in enumerate(sorted(self.catalog))
        }
        self.classes = [self.catalog[label_id] for label_id in sorted(self.catalog)]
        self.clip_frames = clip_frames
        self.frame_stride = frame_stride
        self.train = train

        self.samples = []
        for video_id, video in annotations.items():
            if video["subset"] != split:
                continue
            for segment in video["annotations"]:
                start, end = segment["segment(frames)"]
                if end <= start:
                    continue
                self.samples.append(
                    {
                        "video_id": str(video_id),
                        "start": int(start),
                        "end": int(end),
                        "label_id": int(segment["label_id"]),
                    }
                )

        if not self.samples:
            raise ValueError(f"No {split!r} annotations found")

        normalize = v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Resize((image_size, image_size), antialias=True),
                normalize,
            ]
        )

    def __len__(self):
        return len(self.samples)

    def _read_frame(self, video_id, frame_index):
        video_path = self._video_path(video_id)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(
                f"Could not open video {video_path}. Download Task I videos and "
                "pass their directory with --video-dir."
            )
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = capture.read()
        capture.release()
        if not success:
            raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _read_clip(self, video_id, frame_indices):
        video_path = self._video_path(video_id)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(
                f"Could not open video {video_path}. Download Task I videos and "
                "pass their directory with --video-dir."
            )

        frames = []
        try:
            for frame_index in frame_indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if not success:
                    raise RuntimeError(
                        f"Failed to read frame {frame_index} from {video_path}"
                    )
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
        return frames

    def _video_path(self, video_id):
        candidates = list(self.video_dir.glob(f"{video_id}.mp4"))
        candidates += list(self.video_dir.glob(f"*{video_id}*.mp4"))
        if not candidates:
            raise FileNotFoundError(
                f"Missing video {video_id}.mp4 in {self.video_dir}"
            )
        return candidates[0]

    def __getitem__(self, index):
        sample = self.samples[index]
        start = sample["start"]
        end = sample["end"]
        center = (
            random.randint(start, end)
            if self.train
            else (start + end) // 2
        )

        radius = (self.clip_frames - 1) * self.frame_stride // 2
        clip_start = max(0, center - radius)
        clip_indices = [
            clip_start + offset * self.frame_stride
            for offset in range(self.clip_frames)
        ]

        frames = torch.stack(
            [
                self.transform(frame)
                for frame in self._read_clip(sample["video_id"], clip_indices)
            ]
        )
        label = self.label_to_index[sample["label_id"]]
        return frames.permute(1, 0, 2, 3), label

    def class_weights(self):
        counts = np.zeros(len(self.classes), dtype=np.float64)
        for sample in self.samples:
            counts[self.label_to_index[sample["label_id"]]] += 1
        weights = np.zeros(len(self.samples), dtype=np.float64)
        for index, sample in enumerate(self.samples):
            count = counts[self.label_to_index[sample["label_id"]]]
            weights[index] = 1.0 / count
        return torch.as_tensor(weights, dtype=torch.double)
