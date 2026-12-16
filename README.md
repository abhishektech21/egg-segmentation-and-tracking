# Egg Segmentation & Tracking
### Computer Vision Internship Assignment

A computer vision project implementing classical image segmentation, Segment Anything Model (SAM)-based segmentation, quantitative evaluation, and multi-object egg tracking in video.

## Project Overview

This project implements four computer vision tasks:

1. **SAM-Based Segmentation:** Generate egg segmentation masks using the pretrained Segment Anything Model (SAM).
2. **Classical Segmentation:** Develop an image-processing pipeline using OpenCV without relying on learned segmentation models.
3. **Quantitative Evaluation:** Evaluate segmentation performance using IoU, Dice, Precision, Recall, Specificity, Boundary-F1, and other metrics.
4. **Video Object Tracking:** Detect and track eggs in a video using a Hungarian-algorithm-based multi-object tracking pipeline.

## Demo Video

**Annotated Egg Tracking Video:**

[▶ Watch the Demo Video on Google Drive](https://drive.google.com/file/d/1thpm5MxLXvoWXpksbXxVMD1cqaQW_JuU/view?usp=sharing)

## Project Report

[View the Complete Project Report (PDF)](report/report.pdf)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Image Processing | OpenCV |
| Deep Learning | PyTorch |
| Segmentation Model | Segment Anything Model (SAM) |
| Numerical Computing | NumPy |
| Scientific Computing | SciPy, scikit-image |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
| Object Tracking | Hungarian Algorithm |
| Video Processing | OpenCV, yt-dlp |

## Dataset

- **Source:** Roboflow Egg Dataset.
- **Total Images:** 110.
- **Image Resolution:** 640 × 640.
- **Dataset Type:** Classification dataset.
- **Annotations:** No human-verified segmentation masks were provided.

The original images are preserved without modification.

A leakage-aware grouped split was used:

- Development set: 88 images.
- Evaluation set: 22 images.
- Near-duplicate leakage between splits: 0%.

### Important: Pseudo-Ground-Truth

Since the dataset does not contain human-annotated segmentation masks, SAM-generated masks are used as pseudo-ground-truth.

Therefore, the reported metrics represent agreement with SAM-generated masks rather than accuracy against human-verified annotations.

## System Architecture

```text
                 Egg Image Dataset
                         |
             +-----------+-----------+
             |           |           |
          Task 1      Task 2      Task 4
             |           |           |
          SAM Model   OpenCV      Egg Detection
             |       Classical         |
          Pseudo-GT  Segmentation   Object Tracking
             |           |           |
             +-----------+           |
                     |               |
                 Task 3              |
                 Evaluation         |
                     |               |
               Metrics & Analysis   |
                     |               |
                     +-------+-------+
                             |
                       Final Outputs
```

## Task 1: SAM-Based Egg Segmentation

Implemented pretrained Segment Anything Model (SAM) ViT-B.

**Implementation:**
- Grid-based point prompting.
- Candidate mask generation.
- Geometric and appearance-based filtering.
- Non-maximum suppression.
- Mask refinement and merging.
- Quality-control analysis.

**Output:** 110 binary segmentation masks.

Quality-control results:
- 58 clean masks.
- 52 flagged masks.
- 12 empty masks.

## Task 2: Classical Image Segmentation

Developed a classical image-processing pipeline using OpenCV.

**Techniques:**
- Whiteness-map generation.
- Hysteresis thresholding.
- Morphological operations.
- Connected-component analysis.
- Edge detection and ellipse fitting.
- Geometric filtering and fallback mechanisms.

The final pipeline combines appearance and geometric information to identify egg regions.

## Task 3: Quantitative Evaluation

The segmentation pipeline was evaluated against SAM-generated pseudo-ground-truth masks.

**Evaluation Metrics:**
- Intersection over Union (IoU).
- Dice Coefficient.
- Precision.
- Recall.
- Specificity.
- Boundary F1-score.
- Surface Distance.
- Instance-level Precision and Recall.

### Evaluation Results

| Metric | Development (88) | Evaluation (22) |
|---|---:|---:|
| IoU | 0.495 | 0.327 |
| Dice | 0.526 | 0.398 |
| Precision | 0.631 | 0.616 |
| Recall | 0.481 | 0.333 |
| Specificity | 0.986 | 0.980 |
| Boundary F1 | 0.143 | 0.033 |

The development set was used for experimentation and parameter tuning. The evaluation set was evaluated separately using the final configuration.

## Task 4: Video-Based Egg Detection and Tracking

Implemented a multi-object tracking pipeline for the video *Raw and Boiled Egg Spinning*.

**Techniques:**
- Frame classification.
- Classical egg detection.
- Connected-component analysis.
- Constant-velocity prediction.
- Hungarian algorithm for data association.
- Track lifecycle management.
- Occlusion handling and identity re-acquisition.

**Final Results:**
- Two stable object tracks.
- 1,365 detected observations.
- 69 coasting observations.
- 148 occluded observations.
- 1,582 tracking records.
- No tracking annotations on title-card frames.

### Tracking Outputs

| File | Description |
|---|---|
| `tracked_output.mp4` | Annotated tracking video |
| `tracks.csv` | Frame-wise tracking information |
| `track_summary.json` | Tracking statistics and summary |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/egg-segmentation-and-tracking.git

cd egg-segmentation-and-tracking
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the SAM checkpoint

```bash
python src/prepare_data.py --download-weights
```

### 5. Prepare the dataset

```bash
python src/prepare_data.py --download

python src/prepare_data.py
```

### 6. Download the tracking video

```bash
yt-dlp -f "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]" -o data/video/egg_tracking.mp4 "https://www.youtube.com/watch?v=Y4JyV94y2_A"
```

## Running the Project

### Task 1: SAM Segmentation

```bash
python src/task1_sam.py
python src/task1_recover.py
python src/task1_qc.py
```

### Task 2: Classical Segmentation

```bash
python src/task2_classical.py --set both --tag final
```

### Task 3: Evaluation

```bash
python src/task3_evaluate.py --pred_tag final --sets dev eval

python src/task3_analysis.py
```

### Task 4: Video Tracking

```bash
python src/task4_track.py --video data/video/egg_tracking.mp4
```

## Project Structure

```text
egg-segmentation-and-tracking/
│
├── data/
│   ├── dataset/
│   └── video/
│
├── weights/
│
├── src/
│   ├── common.py
│   ├── task1_sam.py
│   ├── task1_recover.py
│   ├── task1_qc.py
│   ├── task2_classical.py
│   ├── task3_evaluate.py
│   ├── task3_analysis.py
│   ├── task4_track.py
│   ├── make_report.py
│   └── set_drive_link.py
│
├── outputs/
│   ├── sam_masks/
│   ├── classical/
│   ├── evaluation/
│   └── video_tracking/
│
├── report/
│   ├── report.pdf
│   ├── report.html
│   └── figures/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

- Evaluation metrics are based on SAM pseudo-ground-truth rather than human-verified masks.
- White-on-white backgrounds create segmentation challenges.
- SAM-generated pseudo-labels contain some noise and incorrect boundaries.
- Object identity during long occlusions relies primarily on position continuity.
- Fast spinning and motion blur can affect detection quality.

## Future Improvements

- Introduce manually annotated ground-truth masks.
- Improve segmentation in low-contrast backgrounds.
- Explore deep-learning-based egg detection.
- Improve object re-identification during long occlusions.
- Optimize inference for real-time processing.

## AI Tools Disclosure

AI coding assistance was used during implementation, experimentation, debugging, and report preparation. The project methods, experimental results, and implementation are documented for reproducibility.

## Author

**Abhishek**

Computer Science & Engineering (Artificial Intelligence)

Computer Vision | Deep Learning | Image Processing | Object Tracking

---

**Note:** The repository URL should be updated after publishing the project on GitHub. The dataset, pretrained model weights, and large files are excluded from Git where appropriate.