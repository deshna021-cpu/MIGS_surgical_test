import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch
from torchvision.transforms import v2

from migs_phase_recognition.model import SurgicalPhaseRecognizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", default="0", help="Video path or camera index")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    clip_frames = checkpoint["clip_frames"]
    image_size = checkpoint["image_size"]

    model = SurgicalPhaseRecognizer(
        len(checkpoint["classes"]),
        clip_frames=clip_frames,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    transform = v2.Compose(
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
    frames = deque(maxlen=clip_frames)
    writer = None
    started = time.time()
    frame_count = 0
    prediction_counts = {}
    inference_times = []

    while True:
        success, frame = capture.read()
        if not success:
            break
        frame_count += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(transform(rgb))
        prediction = "Waiting..."
        inference_started = time.time()

        if len(frames) == clip_frames:
            clip = torch.stack(list(frames)).permute(1, 0, 2, 3).unsqueeze(0)
            with torch.no_grad():
                logits = model(clip.to(device))
                probability = logits.softmax(dim=1)[0]
            index = int(probability.argmax())
            confidence = float(probability[index])
            prediction = f"{checkpoint['classes'][index]} ({confidence:.2f})"
            prediction_counts[prediction] = prediction_counts.get(prediction, 0) + 1
            inference_times.append(time.time() - inference_started)

        if frame_count <= 12 or frame_count % 20 == 0:
            print(f"frame={frame_count} prediction={prediction}")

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

        if args.output and writer is None:
            fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            writer = cv2.VideoWriter(
                args.output,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                size,
            )
        if writer is not None:
            writer.write(frame)
        if not args.no_display:
            cv2.imshow("MIGS phase recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if args.max_frames and frame_count >= args.max_frames:
            break

    elapsed = time.time() - started
    print(f"Inference stopped after {elapsed:.1f} seconds")
    print(f"Frames processed: {frame_count}")
    if inference_times:
        print(f"Average inference time: {sum(inference_times) / len(inference_times):.4f} seconds")
        print(f"Approximate inference FPS: {1.0 / (sum(inference_times) / len(inference_times)):.2f}")
    print(f"Prediction counts: {prediction_counts}")
    capture.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
