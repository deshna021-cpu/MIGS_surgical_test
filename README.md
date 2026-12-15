# MIGS Surgical Navigation Dataset

This repository accompanies the manuscript:

**Multicenter Fine-Annotated Surgical Video Dataset for Minimally Invasive Glaucoma Surgery**

We present the first multicenter, large-scale, fine-annotated surgical video dataset for minimally invasive glaucoma surgery (MIGS), designed to support the development of computer vision–based surgical phase recognition, instrument and anatomical structure segmentation, and intraoperative navigation systems.

---

## Overview

Minimally invasive glaucoma surgery (MIGS), particularly goniotomy (GT), is technically demanding and requires precise identification of surgical phases, instruments, and key anatomical structures. To facilitate research in surgical video understanding and computer-assisted interventions, this dataset provides:

- Multicenter surgical videos of 120° goniotomy
- Fine-grained annotations by trained ophthalmologists
- Standardized data formats suitable for deep learning research

The dataset is organized into two primary tasks.

---

## Dataset Structure

### Task I: Surgical Phase Recognition
- **Videos**: Untrimmed MIGS surgical videos (MP4)
- **Annotations**: Frame-level phase labels provided in JSON format
- **Purpose**: Temporal localization and real-time recognition of surgical phases

### Task II: Instrument and Anatomical Structure Segmentation
- **Images**: Original surgical frames (JPG)
- **Annotations**: Pixel-wise segmentation masks (grayscale PNG)
- **Videos**: Corresponding MP4 videos (subset of Task I)
- **Purpose**: Semantic segmentation of surgical instruments and key anatomical structures

All data are fully anonymized, with personally identifiable information removed prior to release.

---

## Data Availability

All data in this dataset are publicly available in the Zenodo repository (full dataset)


👉 **Zenodo repository (full dataset)**:  https://zenodo.org/records/19438128 (DOI: 10.5281/zenodo.18231909)


This hybrid hosting strategy ensures long-term accessibility while complying with GitHub storage constraints.

---

## Code Availability

This project builds upon the following open-source models:

- **PIDNet** (semantic segmentation):
  https://github.com/XuJiacong/PIDNet

- **E2E-LOAD** (online surgical phase recognition):
  https://github.com/sqiangcao99/e2e-load

Dataset preparation scripts and examples are provided in this repository.

## Real-time phase recognition baseline

A PyTorch baseline for Task I is included in `migs_phase_recognition/`. It uses
MobileNetV3-Small with temporal shift modules and eight-frame clip sampling.

```powershell
pip install -r requirements.txt

python train.py `
  --annotations "Task I annotation.json" `
  --video-dir C:\path\to\Task_I_videos `
  --epochs 30

python evaluate.py `
  --annotations "Task I annotation.json" `
  --video-dir C:\path\to\Task_I_videos `
  --checkpoint checkpoints/best.pt `
  --split testing

python infer_realtime.py `
  --checkpoint checkpoints/best.pt `
  --source C:\path\to\video.mp4
```

The videos are not stored in this repository. Download the full Task I videos
from the Zenodo release, preserve the MP4 files in one directory, and pass that
directory with `--video-dir`.

To train and run the standalone baseline using only video `16.mp4`:

```powershell
.venv\Scripts\python.exe run_video16.py run `
  --annotations "Task I annotation.json" `
  --video "D:\MIGS\videos\16.mp4" `
  --epochs 15 `
  --max-frames 0 `
  --no-display
```

The script uses temporal holdout clips from this video and writes the trained
checkpoint to `checkpoints\single-video-16.pt`. It processes the full video and
creates `D:\MIGS\video16-inference-full.mp4`. The reported validation score is
within-video only and does not indicate performance on other procedures.

For a detailed explanation of the project implementation, experiment, and
results, see [PROJECT_OUTCOME.md](PROJECT_OUTCOME.md).

---

## License

- **Dataset**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Code**: Please refer to the LICENSE file in this repository

Users are free to use, share, and adapt the data for research purposes, provided appropriate attribution is given.

---

## Citation

If you use this dataset in your research, please cite the corresponding paper:
