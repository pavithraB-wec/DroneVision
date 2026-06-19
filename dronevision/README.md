# DroneVision AI — Drone Image Object Detection & Counting System

A full-stack ML/DL web application that detects, classifies, and counts objects
(trees, buildings, vehicles, water bodies, roads, crops, houses, electric poles,
and custom classes) in drone images using **YOLOv8**, **OpenCV**, and **Flask**.

Also supports an optional **custom/open-vocabulary object search** powered by
**NVIDIA LocateAnything-3B** — type any description (e.g. "boat", "the man in
the red shirt") to find objects YOLOv8 wasn't trained on. Runs on a local
NVIDIA GPU or falls back to NVIDIA's hosted online demo if no GPU is present.
**Note: LocateAnything-3B is research/non-commercial use only per NVIDIA's license.**

## Quick Start

```bash
pip install -r requirements.txt --break-system-packages

# Optional: for instant testing without a custom model, use the pretrained
# COCO YOLOv8 weights (detects person/car/etc., not drone-specific classes):
#   mkdir -p models && python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
#   then copy the downloaded yolov8n.pt to models/best.pt

python app.py
```

Visit **http://localhost:5000**
Default admin login: `admin@dronevision.ai` / `admin123` (change immediately).

## Full Documentation

See [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) for:
- System Architecture Diagram
- Database Schema (ERD)
- Folder Structure
- UML Diagrams (Use Case, Sequence, Activity, Data Flow)
- API Endpoint Reference
- Deployment Guide (MySQL + Gunicorn + Nginx)
- Testing Guide
- Module-by-module explanations in simple language

## Training Your Own Model

1. Collect 1000+ drone images (varied altitude/weather/lighting)
2. Annotate in [Roboflow](https://roboflow.com) → export as YOLOv8 format → place in `dataset/`
3. Edit `dataset/data.yaml` with your class names
4. Run `python train_model.py`
5. Copy `runs/train/dronevision_yolov8/weights/best.pt` → `models/best.pt`

## Project Structure

```
dronevision/
├── app.py                  # Flask app: routes, models, auth, pipeline
├── requirements.txt
├── train_model.py          # YOLOv8 training script
├── dataset/data.yaml       # Dataset config (8 default classes)
├── database/schema.sql     # MySQL/SQLite schema + queries
├── models/                 # Place trained best.pt here
└── app/
    ├── utils/               # image_processing.py, detector.py, report_generator.py
    ├── templates/           # Bootstrap 5 + Jinja2 pages
    └── static/              # CSS, JS, uploads/, results/
```
