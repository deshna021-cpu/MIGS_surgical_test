# MIGS Surgical Phase Recognition: Project Outcome

## 1. Project Objective

This project implements a baseline system for **Task I: Surgical Phase Recognition**
from the MIGS surgical navigation dataset. Its purpose is to classify short
temporal clips from minimally invasive glaucoma surgery videos into surgical
phases.

The implementation supports:

- Training on frame-level phase annotations
- Eight-frame temporal clip recognition
- Testing and validation
- Real-time or offline video inference
- Overlaying the predicted phase on a video
- Producing an annotated output MP4

This is a proof-of-implementation and smoke-test project, not a clinically
validated surgical assistance system.

## 2. Dataset

The repository contains a JSON annotation file:

```text
Task I annotation.json
```

It describes 185 annotated surgical videos. The annotation metadata includes:

- Video ID
- FPS
- Frame count
- Duration
- Data split: training, validation, or testing
- Operation type
- Knife metadata
- GT incision count
- Segment frame ranges
- Segment time ranges
- Phase label
- Numeric label ID

The 185 videos contain 4,986,546 frames and approximately 197,522 seconds of
recorded surgery. The full split is:

| Split | Videos | Frames |
|---|---:|---:|
| Training | 110 | 2,993,142 |
| Validation | 37 | 1,081,067 |
| Testing | 38 | 912,337 |

The eight phase classes are:

| Label ID | Phase |
|---:|---|
| 0 | Carbachol injection |
| 1 | OVDs injection |
| 2 | Gonioscopy |
| 3 | Goniotomy |
| 4 | OVDs irrigation/aspiration |
| 5 | Would closure |
| 6 | Corneal incision by 3.2 mm keratome |
| 7 | Corneal incision by 15 degree keratome |

The videos themselves are not stored in this GitHub repository. They must be
downloaded from the Zenodo record:

https://zenodo.org/records/19438128

## 3. Implemented System

### 3.1 Model

The general baseline uses:

- MobileNetV3-Small as the spatial feature extractor
- A temporal-shift module for frame-to-frame information mixing
- Eight-frame clips
- Two-frame stride between sampled clip frames
- 224 x 224 resized input images
- Mean temporal aggregation
- A linear eight-class classifier

This architecture is a lightweight baseline suitable for experimentation on
real-time hardware. MobileNetV3-Small is intended to reduce computation compared
with a large convolutional or transformer-based model.

### 3.2 Temporal Shift

The temporal-shift module rearranges a fraction of feature channels across
adjacent frames. This adds limited temporal context to a standard 2D CNN without
processing the entire clip through a 3D convolution.

The clip consists of eight frames, with consecutive selected positions separated
by two source frames. The final spatial features are averaged across the eight
temporal positions before phase classification.

### 3.3 Training Pipeline

The general training pipeline:

1. Loads all annotations for a selected split.
2. Converts segment frame ranges into training samples.
3. Randomly samples a center frame inside an annotated segment.
4. Builds an eight-frame temporal clip around that center.
5. Resizes and normalizes frames.
6. Applies balanced random sampling.
7. Trains with cross-entropy and label smoothing.
8. Evaluates on the validation split.
9. Saves the lowest-validation-loss or highest-validation-accuracy checkpoint.

The general scripts are:

- `train.py` for dataset-wide training
- `evaluate.py` for confusion-matrix and accuracy evaluation
- `infer_realtime.py` for webcam or video inference

## 4. One-Video Experiment

To avoid downloading or training on the complete 185-video dataset, this project
was restricted to **video 16**.

### 4.1 Data Preparation

Video 16 was downloaded from the first Zenodo video archive. It was:

- Extracted only as `16.mp4`
- Kept outside the repository at `D:\MIGS\videos\16.mp4`
- Limited to its annotations in `Task I annotation.json`

The downloaded video has a file size of approximately 84.6 MB.

### 4.2 Runtime Setup

The project created an isolated Python environment in:

```text
.venv/
```

The environment used:

- Python 3.12
- PyTorch 2.15.0 CPU build
- Torchvision 0.29.2
- OpenCV 5.1.0
- NumPy 2.5.5

The test machine had no CUDA-enabled PyTorch build, so the smoke test ran on CPU.

Video 16 does not contain examples for all eight dataset classes. The experiment
uses the seven classes present in this video. Where segment annotations overlap,
the later-starting annotation is used as the single frame label because the
baseline model produces one class per clip.

### 4.3 Training Command

```powershell
cd C:\Users\Admin\Documents\GitHub\MIGS_surgical_test

.\.venv\Scripts\python.exe run_video16.py run `
  --annotations "Task I annotation.json" `
  --video "D:\MIGS\videos\16.mp4" `
  --epochs 15 `
  --max-frames 0 `
  --no-display
```

The standalone script:

- Builds a temporal holdout from each labeled phase, so the same available
  phases occur in both training and validation
- Uses 96 training clips and 32 validation clips from this video
- Assigns overlapping frames to the annotation whose segment starts later
- Uses a batch size of four
- Used MobileNetV3-Small ImageNet weights
- Trains for 15 epochs and saves the best validation-accuracy checkpoint
- Runs inference through the full video after training

### 4.4 Training Outcome

The 15-epoch run completed successfully.

| Metric | Result |
|---|---:|
| Best training accuracy | 1.0000 |
| Best temporal validation accuracy | 0.8750 (28/32 clips) |
| Best observed validation macro F1 | 0.8730 |
| Epochs | 15 |
| Device | CPU |
| Checkpoint | `checkpoints/single-video-16.pt` |

The saved checkpoint was selected at epoch 7, which tied for the best
validation accuracy. The best macro F1 was observed at epoch 14, but the
checkpoint selection rule prioritizes accuracy and does not replace a checkpoint
when accuracy ties. The checkpoint is approximately 3.86 MB.

The temporal validation clips come from video 16 itself and are nearby in time
to training clips from the same procedure. Thus, 87.5% is a within-video
temporal-holdout result, not a reliable estimate of performance on a new
procedure.

## 5. One-Video Inference Result

The full 25,083-frame video was processed using the saved checkpoint:

```powershell
.\.venv\Scripts\python.exe run_video16.py infer `
  --checkpoint "checkpoints\single-video-16.pt" `
  --video "D:\MIGS\videos\16.mp4" `
  --device cpu `
  --max-frames 0 `
  --no-display `
  --output "D:\MIGS\video16-inference-full.mp4"
```

### 5.1 Runtime Performance

| Metric | Result |
|---|---:|
| Frames processed | 25,083 |
| Wall-clock time | 681.54 seconds |
| Average model inference time | 0.0216 seconds/frame |
| Approximate model inference speed | 46.30 FPS |

The model inference FPS excludes some video decoding, frame preparation, and
output-writing time. This was an offline CPU run, not a clinical real-time
benchmark.

### 5.2 Accuracy and Predicted Output

The full-video output generated these phase predictions:

| Predicted phase | Frames |
|---|---:|
| Gonioscopy | 5,951 |
| OVDs irrigation/aspiration | 5,273 |
| Would closure | 4,954 |
| OVDs injection | 2,751 |
| Carbachol injection | 2,733 |
| Goniotomy | 2,704 |
| Corneal incision by 3.2 mm keratome | 703 |

The reported frame accuracy was:

- **Temporal holdout frames:** 79.28% (1,837/2,317)
- **All annotated frames:** 93.10% (10,850/11,654)

The all-annotated-frame score includes training portions of video 16 and is
therefore optimistic. The temporal holdout score is the more appropriate
one-video result, but frames from one procedure are highly correlated and this
still does not measure generalization to other surgeries.

The generated full-length overlay video is stored outside the repository:

```text
D:\MIGS\video16-inference-full.mp4
```

## 6. What the Outcome Means

The project outcome is:

1. The dataset annotation schema is usable.
2. A PyTorch MobileNetV3-Small TSM baseline is implemented.
3. Video 16 was downloaded and processed.
4. Training completed for 15 epochs.
5. A model checkpoint was created.
6. Offline real-time-style inference was executed.
7. An annotated full-length MP4 was generated.
8. A temporal holdout accuracy of 79.28% was observed while evaluating the
   complete video.

The project has **not** established:

- Acceptable surgical phase accuracy
- Per-class precision or recall
- Temporal localization quality
- Generalization across surgeons or centers
- Robustness to motion blur or poor visibility
- Clinical validity
- Safe intraoperative use

## 7. Major Limitations

### 7.1 No Full Dataset Training

Only video 16 was used. The general scripts are capable of multi-video training,
but that has not been run.

### 7.2 One Procedure Only

All training and validation clips come from one procedure. The validation clips
are temporal holdouts from that same video, not independent patient or procedure
samples.

### 7.3 Limited Number of Clips

The experiment uses 96 training and 32 validation clips. It also excludes the
15-degree keratome class because video 16 has no annotated examples of that
phase.

### 7.4 Per-Class Error

The best checkpoint did not recognize every class equally well; in particular,
goniotomy recall remained low in the temporal validation sample. At the best
accuracy checkpoint, it failed to identify goniotomy in the small validation
set. Overall accuracy should be interpreted alongside per-class precision,
recall, and F1.

### 7.5 Temporal Leakage Risk

Training and validation clips come from different temporal portions of the
same phase runs in the same procedure. Nearby clips remain visually correlated,
so this split is not a substitute for validating on independent videos.

### 7.6 Overlap Handling

Several surgical phases overlap in the source annotations. A conventional
single-label clip classifier cannot represent simultaneous phases without
multi-label targets or a more advanced hierarchy.

### 7.7 Baseline Architecture

The temporal average is simplistic, and TSM alone may not capture long surgical
context or phase transitions reliably.

## 8. Recommended Next Steps

For a meaningful research baseline:

1. Train on all 110 training videos.
2. Validate on all 37 validation videos.
3. Evaluate only on the 38 testing videos.
4. Train for at least 20–30 epochs.
5. Use a GPU for practical training.
6. Report accuracy, balanced accuracy, macro F1, weighted F1, and confusion matrices.
7. Add precision and recall for every phase.
8. Compare per-video and per-frame performance.
9. Convert overlapping annotations into an explicit multi-label target or split
   precedence rule.
10. Add temporal post-processing, such as a sliding window or TCN.
11. Benchmark decode, preprocessing, GPU inference, and GUI output separately.
12. Use patient-level or video-level isolation between splits.
13. Test under different institutions and surgical equipment.

## 9. Commands

### Setup

```powershell
cd C:\Users\Admin\Documents\GitHub\MIGS_surgical_test
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Train and process video 16

```powershell
.\.venv\Scripts\python.exe run_video16.py run `
  --annotations "Task I annotation.json" `
  --video "D:\MIGS\videos\16.mp4" `
  --epochs 15 `
  --max-frames 0 `
  --no-display
```

### Run full-video inference using the saved checkpoint

```powershell
.\.venv\Scripts\python.exe run_video16.py infer `
  --checkpoint "checkpoints\single-video-16.pt" `
  --video "D:\MIGS\videos\16.mp4" `
  --device cpu `
  --max-frames 0 `
  --no-display `
  --output "D:\MIGS\video16-inference-full.mp4"
```

### Run the full baseline

```powershell
.\.venv\Scripts\python.exe train.py `
  --annotations "Task I annotation.json" `
  --video-dir "C:\path\to\Task_I_videos" `
  --epochs 30
```

## 10. Conclusion

The repository now contains a complete functional skeleton for Task I:
annotation loading, temporal clip preparation, MobileNetV3-Small TSM training,
checkpoint saving, evaluation tooling, real-time-style inference, and annotated
video output.

The completed one-video experiment proves pipeline functionality, but it does
not prove model quality. A meaningful project outcome requires multi-video
training, independent validation and testing splits, full epochs, per-class
metrics, and clinical-scope validation.
