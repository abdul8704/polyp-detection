# 🔬 Nasal Polyp Detection — YOLOv8

End-to-end computer vision project for detecting nasal polyps from CT scan images using **YOLOv8** object detection.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![React](https://img.shields.io/badge/React-Vite-cyan)

---

## 📂 Project Structure

```
polyp-anti/
├── backend/                # FastAPI backend
│   ├── main.py             # API server with /predict endpoint
│   ├── model.py            # YOLOv8 model loader & inference
│   └── requirements.txt    # Python dependencies
│
├── frontend/               # React (Vite) frontend
│   ├── src/
│   │   ├── App.jsx         # Main UI component
│   │   ├── App.css         # Dark theme styling
│   │   ├── index.css       # Global styles
│   │   └── main.jsx        # React entry point
│   ├── index.html
│   └── package.json
│
├── training/               # Training & evaluation scripts
│   ├── train.py            # Train YOLOv8 on the dataset
│   ├── evaluate.py         # Evaluate model (mAP, precision, recall)
│   └── predict.py          # Run inference on a single image
│
├── dataset/                # YOLOv8-format dataset
│   ├── train/images & labels
│   ├── valid/images & labels
│   ├── test/images & labels
│   └── data.yaml
│
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.9+** with pip
- **Node.js 18+** with npm
- A **GPU** is recommended for training (CUDA-supported), but CPU works too

---

### 1. Install Python Dependencies

```bash
# Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# Install backend + training dependencies
pip install -r backend/requirements.txt
```

> The `backend/requirements.txt` includes `ultralytics`, `fastapi`, `uvicorn`, and other required packages.

---

### 2. Train the Model

```bash
cd training

# Train with default settings (50 epochs, batch 16, YOLOv8n)
python train.py --data ../dataset/data.yaml

# Or customize:
python train.py --data ../dataset/data.yaml --epochs 100 --batch 8 --img-size 640 --device 0
```

**Arguments:**

| Argument     | Default              | Description                    |
|-------------|----------------------|--------------------------------|
| `--data`    | `../dataset/data.yaml` | Path to dataset config        |
| `--model`   | `yolov8n.pt`         | Pretrained model to fine-tune  |
| `--epochs`  | `50`                 | Number of training epochs      |
| `--batch`   | `16`                 | Batch size                     |
| `--img-size`| `640`                | Input image resolution         |
| `--device`  | auto                 | `cpu`, `0`, or `0,1` for GPUs  |

Best weights are saved to: `training/runs/train/weights/best.pt`

---

### 3. Evaluate the Model

```bash
cd training
python evaluate.py --weights runs/train/weights/best.pt --data ../dataset/data.yaml
```

Outputs: **mAP50**, **mAP50-95**, **Precision**, **Recall**, and saves confusion matrix plots.

---

### 4. Run Inference on a Single Image

```bash
cd training
python predict.py --image path/to/ct_scan.jpg --weights runs/train/weights/best.pt --conf 0.3
```

The annotated image is saved to `training/output/`.

---

### 5. Run the Web Application

#### Start the Backend

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`. Visit `/docs` for the interactive Swagger UI.

#### Start the Frontend

```bash
cd frontend
npm install    # first time only
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## 🖥️ Web App Features

- **Drag & drop** image upload
- **Confidence threshold** slider (0.0 – 1.0)
- **Real-time detection** results with bounding boxes
- **Detection list** showing class, confidence, and coordinates
- **Loading indicator** during inference
- **Error handling** for invalid files or server issues
- Dark, professional **medical-grade UI**

---

## 🔌 API Reference

### `POST /predict`

Upload a CT scan image for polyp detection.

**Query Parameters:**

| Parameter    | Type  | Default | Description                |
|-------------|-------|---------|----------------------------|
| `confidence` | float | 0.25    | Detection confidence (0–1) |

**Request:** `multipart/form-data` with a `file` field.

**Response:**

```json
{
  "detections": [
    {
      "x1": 120.5,
      "y1": 85.3,
      "x2": 230.1,
      "y2": 190.7,
      "confidence": 0.8765,
      "class_id": 0,
      "class_name": "polyp"
    }
  ],
  "annotated_image": "<base64-encoded JPEG>",
  "count": 1
}
```

### `GET /health`

Health check endpoint.

---

## ⚠️ Environment Variables

| Variable        | Default                                         | Description          |
|----------------|--------------------------------------------------|----------------------|
| `MODEL_WEIGHTS` | `training/runs/train/weights/best.pt` (relative) | Path to model weights |

---

## 📝 License

Dataset sourced from [Roboflow Universe](https://universe.roboflow.com/) under CC BY 4.0.
