import argparse
import json
import random
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import v2
from tqdm import tqdm


CLASSES = [
    "Carbachol injection",
    "OVDs injection",
    "Gonioscopy",
    "Goniotomy",
    "OVDs irrigation/aspiration",
    "Would closure",
    "Corneal incision by 3.2 mm keratome",
    "Corneal incision by 15 degree keratome",
]


class TemporalShift(nn.Module):
    def __init__(self, clip_frames=8, shift_fraction=1 / 8):
        super().__init__()
        self.clip_frames = clip_frames
        self.shift_fraction = shift_fraction

    def forward(self, x):
        batch_frames, channels = x.shape[:2]
        batch_size = batch_frames // self.clip_frames
        x = x.reshape(batch_size, self.clip_frames, channels, *x.shape[2:])
        shifted = torch.zeros_like(x)
        shift_width = max(1, int(channels * self.shift_fraction))
        shifted[:, 1:, :shift_width] = x[:, :-1, :shift_width]
        shifted[:, :-1, shift_width : 2 * shift_width] = x[
            :, 1:, shift_width : 2 * shift_width
        ]
        shifted[:, :, 2 * shift_width :] = x[:, :, 2 * shift_width :]
        return shifted.reshape(batch_frames, channels, *x.shape[3:])


class SurgicalPhaseRecognizer(nn.Module):
    def __init__(self, num_classes=8, clip_frames=8, pretrained=False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.temporal_shift = TemporalShift(clip_frames)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(576, num_classes))

    def forward(self, x):
        batch_size, channels, clip_frames, height, width = x.shape
        if clip_frames != self.temporal_shift.clip_frames:
            raise ValueError(
                f"Expected {self.temporal_shift.clip_frames} frames, got {clip_frames}"
            )
        x = x.permute(0, 2, 1, 3, 4).reshape(
            batch_size * clip_frames, channels, height, width
        )
        x = self.temporal_shift(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = x.reshape(batch_size, clip_frames, -1).mean(dim=1)
        return self.classifier(x)


def image_transform(image_size):
    return v2.Compose(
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


def build_frame_labels(video_annotations):
    frame_count = int(video_annotations["frame_count"])
    frame_labels = [-1] * frame_count
    segments = sorted(
        video_annotations["annotations"],
        key=lambda segment: int(segment["segment(frames)"][0]),
    )
    for segment in segments:
        start, end = map(int, segment["segment(frames)"])
        label_id = int(segment["label_id"])
        for frame_index in range(max(0, start), min(frame_count, end + 1)):
            frame_labels[frame_index] = label_id
    return frame_labels


def build_validation_mask(frame_labels, clip_frames, frame_stride):
    validation_mask = [False] * len(frame_labels)
    radius = (clip_frames - 1) * frame_stride // 2
    run_start = 0
    while run_start < len(frame_labels):
        label_id = frame_labels[run_start]
        run_end = run_start
        while run_end + 1 < len(frame_labels) and frame_labels[run_end + 1] == label_id:
            run_end += 1
        if label_id >= 0:
            safe_start = run_start + radius
            safe_end = run_end - radius
            usable = safe_end - safe_start
            validation_start = safe_start + int(usable * 0.8)
            for frame_index in range(validation_start, safe_end + 1):
                validation_mask[frame_index] = True
        run_start = run_end + 1
    return validation_mask


class Video16Dataset(Dataset):
    def __init__(
        self,
        video_path,
        video_annotations,
        clip_frames,
        frame_stride,
        image_size,
        training,
    ):
        self.video_path = str(video_path)
        self.clip_frames = clip_frames
        self.frame_stride = frame_stride
        self.training = training
        self.transform = image_transform(image_size)
        frame_labels = build_frame_labels(video_annotations)
        frame_count = len(frame_labels)

        self.label_ids = sorted({label_id for label_id in frame_labels if label_id >= 0})
        self.classes = [CLASSES[label_id] for label_id in self.label_ids]
        self.label_to_index = {
            label_id: index for index, label_id in enumerate(self.label_ids)
        }

        radius = (clip_frames - 1) * frame_stride // 2
        per_run_train_count = 12
        per_run_validation_count = 4
        self.samples = []
        run_start = 0
        while run_start < frame_count:
            label_id = frame_labels[run_start]
            run_end = run_start
            while run_end + 1 < frame_count and frame_labels[run_end + 1] == label_id:
                run_end += 1

            if label_id >= 0:
                safe_start = run_start + radius
                safe_end = run_end - radius
                usable = safe_end - safe_start
                train_end = safe_start + int(usable * 0.7)
                validation_start = safe_start + int(usable * 0.8)
                if training:
                    centers = self._evenly_spaced(
                        safe_start,
                        train_end,
                        per_run_train_count,
                    )
                else:
                    centers = self._evenly_spaced(
                        validation_start,
                        safe_end,
                        per_run_validation_count,
                    )
                self.samples.extend((center, label_id) for center in centers)
            run_start = run_end + 1

    @staticmethod
    def _evenly_spaced(start, end, count):
        if end < start:
            return []
        if count == 1:
            return [(start + end) // 2]
        return [
            round(start + index * (end - start) / (count - 1))
            for index in range(count)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        center, label_id = self.samples[index]
        radius = (self.clip_frames - 1) * self.frame_stride // 2
        first_frame = max(0, center - radius)
        frame_indices = [
            first_frame + offset * self.frame_stride
            for offset in range(self.clip_frames)
        ]

        capture = cv2.VideoCapture(self.video_path)
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        try:
            for frame_index in frame_indices:
                frame_index = min(frame_index, max(0, frame_count - 1))
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if not success:
                    raise RuntimeError(
                        f"Could not read frame {frame_index} from {self.video_path}"
                    )
                frames.append(
                    self.transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                )
        finally:
            capture.release()

        clip = torch.stack(frames).permute(1, 0, 2, 3)
        return clip, self.label_to_index[label_id]


def load_video16_annotations(annotation_path):
    with open(annotation_path, "r", encoding="utf-8") as handle:
        annotations = json.load(handle)
    if "16" not in annotations:
        raise KeyError("Video ID 16 was not found in the annotation JSON")
    return annotations["16"]


def save_checkpoint(path, model, args, classes, label_ids):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": classes,
            "label_ids": label_ids,
            "clip_frames": args.clip_frames,
            "frame_stride": args.frame_stride,
            "image_size": args.image_size,
        },
        path,
    )
    print(f"Checkpoint saved: {path}")


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    annotations = load_video16_annotations(args.annotations)

    train_set = Video16Dataset(
        args.video,
        annotations,
        args.clip_frames,
        args.frame_stride,
        args.image_size,
        training=True,
    )
    validation_set = Video16Dataset(
        args.video,
        annotations,
        args.clip_frames,
        args.frame_stride,
        args.image_size,
        training=False,
    )
    if not train_set or not validation_set:
        raise ValueError("Video 16 did not produce both training and validation clips")

    if train_set.label_ids != validation_set.label_ids:
        raise ValueError("Training and validation do not contain the same phase labels")

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=4, shuffle=False)
    model = SurgicalPhaseRecognizer(
        num_classes=len(train_set.classes),
        clip_frames=args.clip_frames,
        pretrained=not args.no_pretrained,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    best_accuracy = -1.0
    for epoch in range(args.epochs):
        model.train()
        for clips, labels in tqdm(
            train_loader, desc=f"Video 16 train {epoch + 1}/{args.epochs}"
        ):
            clips = clips.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(clips)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        train_accuracy, _ = evaluate(model, train_loader, device, len(train_set.classes))
        validation_accuracy, confusion = evaluate(
            model, validation_loader, device, len(validation_set.classes)
        )
        macro_f1 = calculate_macro_f1(confusion)
        print(
            f"epoch={epoch + 1} train_accuracy={train_accuracy:.4f} "
            f"validation_accuracy={validation_accuracy:.4f} "
            f"validation_macro_f1={macro_f1:.4f}"
        )
        print(
            "validation_per_class="
            + json.dumps(
                per_class_metrics(confusion, validation_set.classes),
                ensure_ascii=False,
            )
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            save_checkpoint(
                args.checkpoint,
                model,
                args,
                train_set.classes,
                train_set.label_ids,
            )


def evaluate(model, loader, device, num_classes):
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        for clips, labels in loader:
            predictions = model(clips.to(device)).argmax(dim=1).cpu()
            for actual, predicted in zip(labels, predictions):
                confusion[actual, predicted] += 1
    total = int(confusion.sum())
    accuracy = int(confusion.diag().sum()) / total if total else 0.0
    return accuracy, confusion


def calculate_macro_f1(confusion):
    f1_scores = []
    for index in range(confusion.shape[0]):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum()) - true_positive
        false_negative = int(confusion[index, :].sum()) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(
            2 * true_positive / denominator if denominator else 0.0
        )
    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def per_class_metrics(confusion, classes):
    result = {}
    for index, class_name in enumerate(classes):
        true_positive = int(confusion[index, index])
        predicted_count = int(confusion[:, index].sum())
        actual_count = int(confusion[index, :].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / actual_count if actual_count else 0.0
        result[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "support": actual_count,
        }
    return result


def inference(args):
    device = torch.device(args.device)
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )
    model = SurgicalPhaseRecognizer(
        num_classes=len(checkpoint["classes"]),
        clip_frames=checkpoint["clip_frames"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    video_annotations = load_video16_annotations(args.annotations)
    frame_labels = build_frame_labels(video_annotations)
    validation_mask = build_validation_mask(
        frame_labels,
        checkpoint["clip_frames"],
        checkpoint["frame_stride"],
    )
    label_to_index = {
        label_id: index for index, label_id in enumerate(checkpoint["label_ids"])
    }

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")

    transform = image_transform(checkpoint["image_size"])
    clip_frames = checkpoint["clip_frames"]
    frame_stride = checkpoint["frame_stride"]
    frame_buffer_size = (clip_frames - 1) * frame_stride + 1
    frame_buffer = deque(maxlen=frame_buffer_size)
    prediction_counts = Counter()
    inference_times = []
    annotated_correct = 0
    annotated_total = 0
    holdout_correct = 0
    holdout_total = 0
    writer = None
    processed_frames = 0
    started = time.time()
    output_path = Path(args.output) if args.output else None

    try:
        while not args.max_frames or processed_frames < args.max_frames:
            success, frame = capture.read()
            if not success:
                break
            processed_frames += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_buffer.append(transform(rgb))
            prediction = "Waiting..."

            if len(frame_buffer) == frame_buffer_size:
                sampled_frames = list(frame_buffer)[::frame_stride]
                clip = torch.stack(sampled_frames).permute(1, 0, 2, 3).unsqueeze(0)
                inference_started = time.time()
                with torch.no_grad():
                    probabilities = model(clip.to(device)).softmax(dim=1)[0]
                inference_times.append(time.time() - inference_started)
                class_index = int(probabilities.argmax())
                confidence = float(probabilities[class_index])
                phase = checkpoint["classes"][class_index]
                prediction = f"{phase} ({confidence:.2f})"
                prediction_counts[phase] += 1
                center_frame = (
                    processed_frames - 1 - (clip_frames - 1) * frame_stride // 2
                )
                if 0 <= center_frame < len(frame_labels):
                    actual_label_id = frame_labels[center_frame]
                    if actual_label_id in label_to_index:
                        actual_index = label_to_index[actual_label_id]
                        annotated_total += 1
                        annotated_correct += int(class_index == actual_index)
                        if validation_mask[center_frame]:
                            holdout_total += 1
                            holdout_correct += int(class_index == actual_index)

            if processed_frames <= 12 or processed_frames % 20 == 0:
                print(f"frame={processed_frames} prediction={prediction}")

            cv2.putText(
                frame,
                prediction,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if output_path and writer is None:
                fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
                size = (
                    int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    size,
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {output_path}")
            if writer:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("MIGS phase recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.time() - started
    print(f"Frames processed: {processed_frames}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    if annotated_total:
        print(
            f"All annotated-frame accuracy: "
            f"{annotated_correct / annotated_total:.4f} "
            f"({annotated_correct}/{annotated_total})"
        )
    if holdout_total:
        print(
            f"Temporal holdout frame accuracy: "
            f"{holdout_correct / holdout_total:.4f} "
            f"({holdout_correct}/{holdout_total})"
        )
    if inference_times:
        average = sum(inference_times) / len(inference_times)
        print(f"Average model inference: {average:.4f} seconds/frame")
        print(f"Approximate model inference speed: {1.0 / average:.2f} FPS")
    print(f"Prediction counts: {dict(prediction_counts)}")
    if output_path:
        print(f"Annotated video saved: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standalone single-video MIGS phase-recognition baseline"
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("run", "train", "infer"),
        default="run",
        help="run performs one-epoch training followed by bounded inference",
    )
    parser.add_argument("--annotations", default="Task I annotation.json")
    parser.add_argument("--video", default=r"D:\MIGS\videos\16.mp4")
    parser.add_argument("--checkpoint", default="checkpoints/single-video-16.pt")
    parser.add_argument("--output", default=r"D:\MIGS\video16-inference.mp4")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--clip-frames", type=int, default=8)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode in ("run", "train"):
        train(args)
    if args.mode in ("run", "infer"):
        inference(args)


if __name__ == "__main__":
    main()
