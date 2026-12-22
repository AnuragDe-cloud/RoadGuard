# 🚧 RoadGuard
### AI-Powered Road Damage Detection & Infrastructure Intelligence

**Turning road images into actionable infrastructure intelligence.**

RoadGuard is an AI-powered road monitoring and damage intelligence platform designed to detect, analyze, locate, and track road surface damage using computer vision and geospatial technologies.

By combining deep learning, image processing, and geospatial analysis, RoadGuard aims to streamline road inspection, identify critical damage locations, and support data-driven infrastructure maintenance.

---

## 📌 Overview

Traditional road inspection often relies on manual surveys and periodic assessments. RoadGuard aims to automate this process through an intelligent detection and monitoring pipeline.

The platform is being developed to:

- Automatically identify road damage from images and video.
- Classify different types of road surface deterioration.
- Associate detected damage with geographical coordinates.
- Analyze damage severity and identify high-priority locations.
- Support infrastructure authorities in monitoring and maintenance workflows.

---

## 🚀 Key Features

### 1. AI-Based Road Damage Detection
- YOLO-based object detection pipeline.
- Identification of potholes and different road crack patterns.
- Bounding-box localization of detected damage.
- Image-based inference and model evaluation.
- FastAPI endpoint for image-based road damage detection.
- Structured JSON responses containing damage classes, confidence scores, and bounding-box coordinates.

### 2. Geospatial Intelligence *(In Development)*
- GPS-based road damage localization.
- Spatial clustering of nearby damage reports.
- Identification of road damage hotspots.
- Geographical visualization of reported issues.

### 3. Damage Analysis & Prioritization *(Planned)*
- Damage severity assessment.
- Priority scoring for maintenance requirements.
- Aggregation of nearby damage reports.
- Data-driven maintenance recommendations.

### 4. Intelligent Maintenance Tracking *(Planned)*
- Centralized road damage reporting.
- Issue verification and assignment.
- Maintenance status monitoring.
- Repair progress tracking.

---

## 🧠 AI & Machine Learning

RoadGuard's AI pipeline uses computer vision and deep learning to identify road surface damage.

**Current detection classes:**

| Class ID | Damage Category |
|---|---|
| 0 | Longitudinal Crack |
| 1 | Transverse Crack |
| 2 | Alligator Crack |
| 3 | Other Corruption |
| 4 | Pothole |

### Current Dataset

The initial detection pipeline uses a sample of the RDD2022 road damage dataset.

| Dataset Split | Images |
|---|---:|
| Training | 643 |
| Validation | 161 |
| Original Test | 190 |

### Baseline Model

- **Architecture:** YOLO11n
- **Approach:** Transfer Learning
- **Training Epochs:** 50
- **Image Size:** 640 × 640
- **Hardware:** NVIDIA GeForce RTX 4050

**Initial Validation Results:**

| Metric | Score |
|---|---:|
| Precision | 50.88% |
| Recall | 33.11% |
| mAP@50 | 32.70% |
| mAP@50–95 | 14.09% |

*These are preliminary baseline evaluation results. Further training, evaluation, and optimization are planned.*

---

## ⚙️ Backend & API

RoadGuard currently includes a FastAPI backend connected to the trained YOLO11n detection model.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Backend health check |
| POST | `/detect` | Detect road damage in an uploaded image |

### Detection API Workflow

1. Accepts an uploaded JPG or PNG image.
2. Decodes the image using OpenCV.
3. Runs inference using the trained YOLO11n model.
4. Extracts detected damage categories and confidence scores.
5. Returns bounding-box coordinates in JSON format.

**Example response:**

```json
{
  "filename": "road.jpg",
  "total_detections": 1,
  "detections": [
    {
      "class_id": 4,
      "class_name": "pothole",
      "confidence": 0.85,
      "bounding_box": {
        "x1": 120.0,
        "y1": 90.0,
        "x2": 340.0,
        "y2": 280.0
      }
    }
  ]
}
```

*Example response for illustration; actual detections depend on the uploaded image.*

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Object Detection | Ultralytics YOLO11n |
| Deep Learning | PyTorch |
| Backend API | FastAPI |
| API Server | Uvicorn |
| Database | PostgreSQL |
| Geospatial Database | PostGIS |
| Version Control | Git & GitHub |

---

## 📂 Project Structure

```text
RoadGuard/
│
├── ai_engine/
│   ├── detection/
│   ├── processing/
│   └── tracking/
│
├── backend/
│   ├── api/
│   ├── core/
│   ├── models/
│   ├── schemas/
│   ├── services/
│   │   └── detection_service.py
│   ├── __init__.py
│   └── main.py
│
├── database/
│
├── datasets/
│   └── road_damage/
│
├── docs/
│
├── experiments/
│   └── detection/
│       ├── roadguard_baseline/
│       ├── evaluation/
│       └── predictions/
│
├── intelligence/
│
├── scripts/
│   ├── inspect_dataset.py
│   ├── check_annotations.py
│   ├── convert_to_yolo.py
│   ├── validate_yolo.py
│   ├── visualize_yolo.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate_model.py
│
├── tests/
├── workers/
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Getting Started

### Prerequisites

- Python 3.12
- Git
- NVIDIA GPU with compatible CUDA-enabled PyTorch (optional, for GPU acceleration)

### 1. Clone the repository

```bash
git clone https://github.com/AnuragDe-cloud/RoadGuard.git

cd RoadGuard
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip

pip install ultralytics opencv-python matplotlib fastapi uvicorn python-multipart numpy
```

### 4. Prepare the dataset

Place the RDD2022 sample dataset in:

```text
datasets/road_damage/raw/RDD2022_sample/
```

Run the dataset inspection and conversion scripts:

```bash
python scripts/inspect_dataset.py

python scripts/check_annotations.py

python scripts/convert_to_yolo.py

python scripts/validate_yolo.py
```

### 5. Train the baseline detection model

```bash
python scripts/train.py
```

### 6. Run inference

After training:

```bash
python scripts/predict.py
```

### 7. Start the RoadGuard API

The API requires the trained model weights at:

```text
experiments/detection/roadguard_baseline/weights/best.pt
```

Start the backend:

```bash
uvicorn backend.main:app --reload
```

Access the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Use the `/detect` endpoint to upload a road image and receive structured damage detection results.

**Note:** The dataset and trained model weights are not included in the Git repository. You must provide the dataset locally and train the model before running the complete pipeline.

---

## 👥 Contributors

- **Anurag De** — AI & Systems Lead
- **Daksh Saini** — Application & Platform Lead

---

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <b>RoadGuard — Building smarter roads through AI and geospatial intelligence.</b>
</p>
