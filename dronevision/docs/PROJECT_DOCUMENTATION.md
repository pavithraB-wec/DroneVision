# DroneVision AI — Drone Image Object Detection & Counting System
### Complete Project Documentation

---

## 1. System Architecture Diagram

```mermaid
graph TB
    subgraph Client["Client (Browser)"]
        UI[Bootstrap 5 UI<br/>HTML/CSS/JS/Chart.js]
    end

    subgraph Server["Flask Application Server"]
        Auth[Authentication Module]
        UploadM[Upload Module]
        Preprocess[OpenCV Preprocessing]
        Detect[YOLOv8 Detection Engine]
        Counter[Object Counting Module]
        Report[Report Generator<br/>PDF / CSV / Excel]
        API[REST API Endpoints]
    end

    subgraph DataLayer["Data Layer"]
        DB[(SQLite / MySQL<br/>Users, Images, Detections)]
        FS[(File Storage<br/>uploads/ & results/)]
    end

    subgraph MLModel["ML Model"]
        YOLO[YOLOv8 .pt Weights<br/>Trained on Drone Dataset]
    end

    UI -->|HTTP Requests| Auth
    UI -->|Upload Image| UploadM
    UI -->|AJAX| API

    Auth --> DB
    UploadM --> FS
    UploadM --> Preprocess
    Preprocess --> Detect
    Detect --> YOLO
    Detect --> Counter
    Counter --> DB
    Counter --> FS
    Report --> DB
    API --> DB

    UI -->|View Results/Reports| Report
```

---

## 2. Database Schema (ER Diagram)

```mermaid
erDiagram
    USERS {
        int user_id PK
        string name
        string email
        string password
        string role
        datetime created_at
    }
    IMAGES {
        int image_id PK
        int user_id FK
        string image_name
        datetime upload_date
        string image_path
        string result_path
    }
    DETECTIONS {
        int detection_id PK
        int image_id FK
        string object_name
        float confidence_score
        int count
        datetime detected_at
    }

    USERS ||--o{ IMAGES : uploads
    IMAGES ||--o{ DETECTIONS : contains
```

See `database/schema.sql` for full SQL DDL and example queries.

---

## 3. Folder Structure

```
dronevision/
├── app.py                       # Main Flask application (routes, models, logic)
├── requirements.txt             # Python dependencies
├── train_model.py               # YOLOv8 training script
├── dataset/
│   └── data.yaml                # YOLOv8 dataset configuration
├── database/
│   └── schema.sql                # MySQL/SQLite schema + sample queries
├── models/
│   └── best.pt                  # Trained YOLOv8 weights (place here after training)
└── app/
    ├── utils/
    │   ├── image_processing.py  # OpenCV preprocessing (resize, denoise, CLAHE)
    │   ├── detector.py           # YOLOv8 wrapper: detect, draw boxes, count
    │   └── report_generator.py  # PDF & Excel report builders
    ├── templates/
    │   ├── base.html             # Shared layout (navbar, footer)
    │   ├── index.html            # Home page
    │   ├── about.html            # About project
    │   ├── login.html
    │   ├── register.html
    │   ├── forgot_password.html
    │   ├── dashboard.html        # Stats + Chart.js bar/pie charts
    │   ├── upload.html           # Drag-and-drop upload
    │   ├── results.html          # Detection results page
    │   ├── reports.html          # Report history + export links
    │   ├── admin.html             # Admin panel
    │   └── contact.html
    └── static/
        ├── css/style.css
        ├── js/main.js
        ├── uploads/               # Original uploaded images
        └── results/               # Annotated output images
```

---

## 4. Workflow (Activity Diagram)

```mermaid
flowchart TD
    A([User Uploads Drone Image]) --> B[Validate File Type & Size]
    B -->|Invalid| B1[Show Error Message] --> A
    B -->|Valid| C[Save Original Image]
    C --> D[OpenCV Preprocessing:<br/>Resize, Denoise, CLAHE Contrast]
    D --> E[YOLOv8 Inference]
    E --> F[Draw Bounding Boxes + Labels + Confidence]
    F --> G[Count Objects per Class]
    G --> H[(Store Image + Detection Records in DB)]
    H --> I[Render Results Page:<br/>Original + Annotated Image + Counts]
    I --> J[Update Dashboard Stats & Charts]
    I --> K{User Requests Report?}
    K -->|Yes| L[Generate PDF / CSV / Excel]
    K -->|No| M([End])
    L --> M
```

---

## 5. Use Case Diagram

```mermaid
graph LR
    User((User))
    Admin((Admin))

    User --> UC1[Register / Login]
    User --> UC2[Upload Drone Image]
    User --> UC3[View Detection Results]
    User --> UC4[View Dashboard & Charts]
    User --> UC5[Download Reports<br/>PDF/CSV/Excel]
    User --> UC6[Reset Password]

    Admin --> UC1
    Admin --> UC7[Manage Users]
    Admin --> UC8[View All Detection Logs]
    Admin --> UC9[View System Analytics]
    Admin --> UC3
    Admin --> UC4
```

---

## 6. Sequence Diagram — Image Upload & Detection

```mermaid
sequenceDiagram
    actor User
    participant UI as Web UI (Bootstrap)
    participant Flask as Flask Backend
    participant CV as OpenCV Preprocessor
    participant YOLO as YOLOv8 Model
    participant DB as Database

    User->>UI: Select/Drop drone image
    UI->>Flask: POST /upload (multipart/form-data)
    Flask->>Flask: Validate file type & size
    Flask->>Flask: Save original image to disk
    Flask->>CV: preprocess_image(path)
    CV-->>Flask: processed image path
    Flask->>YOLO: detect_and_count(processed_path)
    YOLO-->>Flask: detections[], counts{}
    Flask->>Flask: Draw bounding boxes -> save annotated image
    Flask->>DB: INSERT INTO images (...)
    Flask->>DB: INSERT INTO detections (...) for each class
    DB-->>Flask: image_id
    Flask-->>UI: Redirect to /results/<image_id>
    UI->>Flask: GET /results/<image_id>
    Flask->>DB: SELECT image + detections
    DB-->>Flask: result rows
    Flask-->>UI: Render results.html (images, counts, charts)
    UI-->>User: Display annotated image, counts, download buttons
```

---

## 7. Data Flow Diagram (Level 1)

```mermaid
flowchart LR
    U[User] -->|Drone Image| P1[1.0 Upload & Validate]
    P1 -->|Raw Image File| D1[(Image Storage)]
    P1 -->|Image| P2[2.0 Preprocess<br/>OpenCV]
    P2 -->|Enhanced Image| P3[3.0 Detect Objects<br/>YOLOv8]
    P3 -->|Annotated Image| D1
    P3 -->|Detections List| P4[4.0 Count & Aggregate]
    P4 -->|Counts per Class| D2[(Database:<br/>images, detections)]
    D2 -->|Stats Query| P5[5.0 Dashboard &<br/>Visualization]
    P5 -->|Charts/Tables| U
    D2 -->|Detection Records| P6[6.0 Report Generator]
    P6 -->|PDF/CSV/Excel| U
    D1 -->|Stored Images| P5
```

---

## 8. ML Pipeline (already implemented in `train_model.py`)

```
Dataset Collection (1000+ drone images, multiple altitudes/weather/lighting)
        │
        ▼
Image Annotation (Roboflow — bounding boxes per class)
        │
        ▼
Data Preprocessing (Roboflow export -> YOLOv8 format: train/valid/test split)
        │
        ▼
Train YOLOv8 (train_model.py -> model.train(data='dataset/data.yaml', epochs=100))
        │
        ▼
Model Validation (model.val() -> mAP50, precision, recall — target mAP50 > 0.90)
        │
        ▼
Model Testing (run inference on held-out test images)
        │
        ▼
Deploy Trained Model (copy best.pt -> models/best.pt)
        │
        ▼
Web Application Integration (app/utils/detector.py loads models/best.pt)
```

---

## 9. API Endpoints Reference

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/` | No | Home page |
| GET | `/about` | No | About project page |
| GET | `/contact` | No | Contact page |
| GET/POST | `/register` | No | User registration |
| GET/POST | `/login` | No | User login |
| GET | `/logout` | Yes | Logout, clear session |
| GET/POST | `/forgot-password` | No | Reset password by email |
| GET | `/dashboard` | Yes | User dashboard with stats & chart data |
| GET/POST | `/upload` | Yes | Upload image, runs full detection pipeline |
| GET | `/results/<image_id>` | Yes | View annotated image + counts |
| GET | `/reports` | Yes | List of past detection reports |
| GET | `/reports/export/<image_id>/<fmt>` | Yes | Export `pdf`, `csv`, or `excel` |
| GET | `/api/class-counts` | Yes | JSON: object counts per class (Chart.js) |
| GET | `/admin` | Admin | Admin dashboard (users, images, analytics) |
| GET | `/admin/delete-user/<user_id>` | Admin | Delete a user account |

---

## 10. Deployment Guide

### 10.1 Local Development (SQLite)

```bash
# 1. Clone/extract project
cd dronevision

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place trained YOLOv8 weights
#    (use yolov8n.pt initially for testing, replace with your trained best.pt)
cp path/to/best.pt models/best.pt

# 5. Run the app (auto-creates SQLite DB + default admin)
python app.py
# App runs at http://localhost:5000
# Default admin: admin@dronevision.ai / admin123  -> CHANGE THIS IMMEDIATELY
```

### 10.2 Production (MySQL + Gunicorn + Nginx)

**Step 1 — Set up MySQL**
```bash
mysql -u root -p < database/schema.sql
```

**Step 2 — Update `app.py` config**
```python
app.config['SQLALCHEMY_DATABASE_URI'] = \
    'mysql+pymysql://dbuser:dbpassword@localhost/dronevision'
```

**Step 3 — Install production dependencies**
```bash
pip install -r requirements.txt
```

**Step 4 — Run with Gunicorn**
```bash
gunicorn -w 4 -b 0.0.0.0:8000 app:app
```

**Step 5 — Nginx reverse proxy (example config)**
```nginx
server {
    listen 80;
    server_name dronevision.example.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    location /static/ {
        alias /var/www/dronevision/app/static/;
    }

    client_max_body_size 10M;   # match MAX_CONTENT_LENGTH
}
```

**Step 6 — Run as a systemd service**
```ini
# /etc/systemd/system/dronevision.service
[Unit]
Description=DroneVision AI Flask App
After=network.target

[Service]
User=www-data
WorkingDirectory=/var/www/dronevision
ExecStart=/var/www/dronevision/venv/bin/gunicorn -w 4 -b 127.0.0.1:8000 app:app
Restart=always

[Install]
WantedBy=multi-user.target
```

### 10.3 Security Checklist Before Going Live
- Change `SECRET_KEY` to a long random value (e.g. `secrets.token_hex(32)`)
- Change the default admin password immediately after first login
- Set `SESSION_COOKIE_SECURE = True` and use HTTPS
- Restrict `MAX_CONTENT_LENGTH` appropriately
- Use environment variables for DB credentials (don't hardcode)
- Enable proper email-based password reset (current version is simplified)

---

## 11. Testing Guide

### 11.1 Manual Test Cases

| # | Test Case | Steps | Expected Result |
|---|-----------|-------|------------------|
| 1 | Registration | Register with new email | Account created, redirected to login |
| 2 | Duplicate email | Register with existing email | Error: "Email already registered" |
| 3 | Login success | Login with correct credentials | Redirect to dashboard |
| 4 | Login failure | Login with wrong password | Error: "Invalid email or password" |
| 5 | Upload valid image | Upload .jpg drone image | Redirect to results page with annotated image |
| 6 | Upload invalid type | Upload .pdf | Error: "Only JPG, JPEG, PNG files are allowed" |
| 7 | Oversized upload | Upload file > 10MB | Flask returns 413 error |
| 8 | Detection counts | View results page | Counts table matches bounding boxes in image |
| 9 | Dashboard charts | Open dashboard after uploads | Bar + pie charts render with correct totals |
| 10 | PDF export | Click "Download PDF" | PDF downloads with image + table |
| 11 | CSV export | Click "Download CSV" | CSV downloads with object,count,confidence |
| 12 | Excel export | Click "Download Excel" | .xlsx downloads with formatted table |
| 13 | Admin access | Login as non-admin, visit `/admin` | Redirected with "Admin access only" |
| 14 | Admin delete user | Admin deletes a user | User and their images/detections removed |
| 15 | Forgot password | Reset password via form | Can log in with new password |

### 11.2 Model Performance Testing

```bash
python -c "
from train_model import validate_model
validate_model(weights='models/best.pt', data_yaml='dataset/data.yaml')
"
```
Check that:
- `mAP50 > 0.90` (meets the 90% accuracy requirement)
- Inference time per image < 5 seconds (test with `time` command on `detect_and_count`)

### 11.3 Unit Test Example (pytest)

```python
# tests/test_image_processing.py
import cv2
import numpy as np
from app.utils.image_processing import preprocess_image

def test_preprocess_creates_output(tmp_path):
    # Create a dummy test image
    img = np.zeros((500, 500, 3), dtype=np.uint8)
    img_path = tmp_path / "test.jpg"
    cv2.imwrite(str(img_path), img)

    result_path = preprocess_image(str(img_path))
    result = cv2.imread(result_path)

    assert result is not None
    assert result.shape[0] <= 1280 and result.shape[1] <= 1280
```

---

## 12. Custom Object Classes

To add a new object class (e.g., "solar_panel"):

1. Add new images containing solar panels to your dataset
2. Annotate them in Roboflow with the new class label
3. Update `dataset/data.yaml`:
   ```yaml
   nc: 9
   names:
     ...
     8: solar_panel
   ```
4. Re-export the dataset and retrain: `python train_model.py`
5. Replace `models/best.pt` with the new weights — no Flask code changes needed,
   since `detector.py` reads class names directly from the model.

---

## 13. Example Output Format

```
Detection Summary for: drone_field_001.jpg
-------------------------------------------
Trees:          125   (avg confidence: 91.4%)
Buildings:       12   (avg confidence: 95.2%)
Vehicles:         8   (avg confidence: 88.7%)
Water Bodies:     2   (avg confidence: 97.1%)
Roads:            4   (avg confidence: 93.0%)
-------------------------------------------
Total Objects:  151
```

This is exactly what is displayed on the Results page and exported in the PDF/CSV/Excel reports.

---

## 14. Custom / Open-Vocabulary Object Search (NVIDIA LocateAnything-3B)

In addition to the 8 YOLOv8-trained classes, DroneVision AI lets a user type a
plain-English description of any other object to search for — e.g. "boat",
"solar panel", or "the man in the red shirt" — using **NVIDIA LocateAnything-3B**.
YOLOv8 always runs first and remains the primary engine; the custom search is
an optional add-on triggered only when the user fills in the "Find a custom
object" box on the upload page.

### How it fits into the pipeline

```
Upload Image
    │
    ▼
OpenCV Preprocessing
    │
    ▼
YOLOv8 Detection (8 trained classes) ──────────────► always runs
    │
    ▼
Custom object box filled in? ──No──► skip to results
    │ Yes
    ▼
LocateAnything-3B open-vocabulary search ──► boxes overlaid in
    │                                          dashed magenta on the
    │                                          same annotated image
    ▼
Combined counts stored in DB (source = 'yolov8' or 'custom')
    │
    ▼
Results page / Dashboard / Reports (PDF, CSV, Excel)
```

### Two backends, auto-selected (`utils/open_vocab_detector.py`)

| Backend | Requires | Speed | Notes |
|---|---|---|---|
| **Local** | NVIDIA GPU + `transformers`/`torch` | Fast after first ~8GB download | Runs entirely on your machine, no internet needed after setup |
| **Remote** | `gradio_client` + internet | Slower, depends on public demo uptime | Calls NVIDIA's hosted Hugging Face Space — no GPU required |

`get_backend_status()` checks which is available and the upload page shows a
live badge: **GPU ready**, **Online demo mode**, or **Unavailable**. If neither
backend is available, the app does **not** crash — it flashes a clear message
and continues with the YOLOv8 results only.

### Important: License Restriction

> NVIDIA LocateAnything-3B is released for **research / learning use only**.
> NVIDIA's license **does not permit commercial use**. This module is wired in
> as an optional, clearly-labeled feature so the choice is yours — before any
> commercial deployment of DroneVision AI, replace it with a commercially
> licensed open-vocabulary detector (e.g. an Apache-2.0 model like OWL-ViT, or
> a custom-trained YOLO-World build).

### Database changes

The `detections` table gained a `source` column (`'yolov8'` or `'custom'`) so
results, dashboards, and exports can distinguish trained-class detections from
open-vocabulary ones:

```sql
ALTER TABLE detections ADD COLUMN source VARCHAR(20) DEFAULT 'yolov8';
```

### Visual distinction on the annotated image

- **Solid colored boxes** = YOLOv8 trained classes (tree, building, vehicle, etc.)
- **Dashed magenta boxes** = custom search result via LocateAnything-3B

This keeps the two detection sources clearly separable at a glance, which
matters in crowded drone scenes where both might appear together.

### Setup for the local GPU backend

```bash
pip install transformers torch torchvision pillow
# First call to detect_custom_objects() downloads ~8GB of weights
```

### Setup for the remote (no-GPU) backend

```bash
pip install gradio_client pillow
```
The remote backend calls NVIDIA's public Space at
`huggingface.co/spaces/nvidia/LocateAnything`. If NVIDIA changes that Space's
API signature, update the `client.predict(...)` call in
`utils/open_vocab_detector.py::_detect_remote()` — check the Space's "Use via
API" page for the current parameter names.

---

## 15. Module Explanations (Simple Words)

- **Authentication Module**: Lets people create accounts, log in safely (passwords are scrambled/hashed, never stored as plain text), and reset forgotten passwords.
- **Upload Module**: The page where users drop or pick a drone photo. It checks the file is a real image and not too big before accepting it.
- **OpenCV Preprocessing**: Cleans up the photo — shrinks it to a manageable size, removes graininess (noise), and brightens/sharpens details so the AI can "see" better.
- **YOLOv8 Detection Engine**: The AI brain. It looks at the cleaned photo and draws a box around every tree, building, car, etc. it recognizes, along with how confident it is (e.g., 91% sure it's a tree).
- **Custom Object Search (LocateAnything-3B)**: A second, optional AI that can find anything you describe in plain English — even things YOLOv8 was never trained on — by drawing a dashed magenta box around matches.
- **Object Counting Module**: Simply tallies up how many boxes belong to each category (125 trees, 12 buildings...).
- **Database**: A filing cabinet that remembers every user, every photo uploaded, and every count — so the dashboard and history pages can show past results.
- **Dashboard & Charts**: Turns the numbers in the database into easy-to-read bar charts and pie charts.
- **Report Generator**: Packages the results into a PDF, CSV, or Excel file the user can download and share.
- **Admin Panel**: A special page only admins can see, for managing all users and viewing everything uploaded across the whole system.
