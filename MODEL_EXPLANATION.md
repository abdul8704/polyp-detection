# 🔬 Nasal Polyp Detection Using YOLOv8 — Model Explanation

---

## 1. What Are Nasal Polyps?

**Nasal polyps** are soft, painless, non-cancerous growths that develop on the lining of the nasal passages or sinuses. They hang down like teardrops or grapes and result from chronic inflammation due to conditions like asthma, recurring infections, allergies, drug sensitivities, or immune disorders.

### Why Detection Matters

- **Prevalence**: Nasal polyps affect approximately **1–4% of the general population** and up to **40% of patients with chronic rhinosinusitis**.
- **Symptoms**: Obstruction of airflow, loss of smell, facial pressure, and recurrent sinus infections.
- **Diagnosis**: Typically diagnosed via **CT (Computed Tomography) scans** of the sinuses, where polyps appear as soft-tissue opacities within the paranasal sinuses.
- **Clinical Challenge**: Manual identification of polyps in CT scans is time-consuming and subject to inter-observer variability. Automated detection using deep learning can provide faster, more consistent results and serve as a **decision-support tool** for ENT specialists.

### How CT Scans Show Polyps

In CT images, nasal polyps appear as **grey, rounded, soft-tissue masses** within the nasal cavity or sinuses. They can vary significantly in size — from small localized growths to large masses that completely obstruct the sinus cavity. This variability makes automated detection both challenging and valuable.

---

## 2. The Dataset

### Source

The dataset was obtained from [Roboflow Universe](https://universe.roboflow.com/abduls-workspace-wffbk/nasal-polyps-rlqsy-eggke/dataset/1) and is licensed under **CC BY 4.0**.

### Composition

| Split        | Images | Purpose                                    |
|-------------|--------|--------------------------------------------|
| **Training**   | 390    | Model learns to detect polyps              |
| **Validation** | 30     | Monitors performance during training       |
| **Test**       | 30     | Final, unbiased evaluation of model        |
| **Total**      | **450**| All sourced CT scan images of nasal polyps |

### Annotations

- **Format**: YOLOv8 (`.txt` files with normalized bounding box coordinates)
- **Classes**: 1 — `polyp`
- **Each label line**: `class_id  x_center  y_center  width  height` (all normalized 0–1)

### Pre-Processing Applied

| Step | Details |
|------|---------|
| Auto-orientation | Pixel data corrected using EXIF metadata |
| Resize | All images resized to **640×640 pixels** (stretch) |

### Augmentations Applied (3× per source image)

| Augmentation | Details |
|-------------|---------|
| Horizontal flip | 50% probability |
| Random rotation | −10° to +10° |
| Brightness adjustment | 0% to +10% |
| Exposure adjustment | −10% to +10% |
| Salt & pepper noise | 0.1% of pixels |

These augmentations increase the effective dataset size and help the model generalize better by exposing it to varied lighting conditions, orientations, and noise levels.

### Dataset Label Distribution

![Label Distribution](docs/labels.jpg)

---

## 3. Libraries & Tools Used

### Core Libraries

| Library | Version | Purpose | Why We Chose It |
|---------|---------|---------|-----------------|
| **Ultralytics** | ≥ 8.0 | YOLOv8 model training, evaluation, inference | Industry-standard library; provides the complete YOLOv8 pipeline in a single, well-documented package with a simple Python API |
| **PyTorch** | ≥ 2.0 | Deep learning backend | Ultralytics' foundation; best-in-class GPU acceleration, dynamic computation graphs, and massive ecosystem |
| **OpenCV** | ≥ 4.7 | Image I/O, annotation rendering, pre/post-processing | The de-facto standard for computer vision; fast C++ backend with Python bindings |
| **NumPy** | ≥ 1.24 | Array operations for image data | Universal numerical computing; underpins both OpenCV and PyTorch |
| **Pillow** | ≥ 9.0 | Image format conversion and manipulation | Lightweight and widely compatible for image decoding in web APIs |

### Web Application Libraries

| Library | Purpose | Why We Chose It |
|---------|---------|-----------------|
| **FastAPI** | Backend REST API framework | Fastest Python web framework; automatic OpenAPI docs, async support, type validation via Pydantic |
| **Uvicorn** | ASGI server for FastAPI | High-performance async server; production-ready with hot-reload for development |
| **python-multipart** | File upload parsing | Required by FastAPI for `multipart/form-data` file uploads |
| **React** (Vite) | Frontend UI | Component-based architecture; best developer experience with Vite's instant HMR |

### Why Ultralytics YOLOv8 Specifically?

1. **Unified API**: Training, validation, prediction, and export are all accessible via `model.train()`, `model.val()`, `model.predict()` — no boilerplate needed.
2. **State-of-the-art performance**: YOLOv8 achieves top accuracy on COCO benchmarks while remaining real-time on consumer GPUs.
3. **Anchor-free design**: Unlike YOLOv5, YOLOv8 is anchor-free — it predicts object centers directly, which reduces hyperparameter tuning.
4. **Built-in augmentation**: Mosaic, mixup, and other augmentations are applied automatically during training.
5. **Easy fine-tuning**: Transfer learning from COCO-pretrained weights with a single argument.

---

## 4. The Learning Algorithm — YOLOv8 in Detail

### 4.1 What is YOLO?

**YOLO (You Only Look Once)** is a family of real-time object detection algorithms. Unlike two-stage detectors (e.g., Faster R-CNN) that first propose regions and then classify them, YOLO performs detection in a **single forward pass** through the neural network — making it exceptionally fast.

**YOLOv8** (released by Ultralytics in January 2023) is the latest evolution, introducing:
- Anchor-free detection head
- Decoupled head architecture (separate branches for classification & localization)
- Improved feature pyramid network
- Advanced loss functions (Distribution Focal Loss)

### 4.2 Architecture Overview

YOLOv8 consists of three major components:

```mermaid
graph LR
    subgraph Input
        A["CT Scan Image<br/>640×640×3"]
    end

    subgraph Backbone["🔷 Backbone (CSPDarknet)"]
        B1["Conv Stem"] --> B2["C2f Block ×1"]
        B2 --> B3["C2f Block ×2"]
        B3 --> B4["C2f Block ×3"]
        B4 --> B5["SPPF"]
    end

    subgraph Neck["🔶 Neck (PAN-FPN)"]
        N1["Upsample + Concat"] --> N2["C2f Fusion"]
        N2 --> N3["Upsample + Concat"]
        N3 --> N4["C2f Fusion"]
        N4 --> N5["Downsample + Concat"]
        N5 --> N6["C2f Fusion"]
    end

    subgraph Head["🔴 Detection Head (Decoupled)"]
        H1["Classification Branch<br/>(Is it a polyp?)"]
        H2["Regression Branch<br/>(Where is the polyp?)"]
    end

    A --> B1
    B5 --> N1
    N6 --> H1
    N6 --> H2

    subgraph Output
        O["Bounding Boxes<br/>+ Class Scores<br/>+ Confidence"]
    end

    H1 --> O
    H2 --> O
```

### 4.3 Component Breakdown

#### 🔷 Backbone — CSPDarknet53

The backbone is responsible for **feature extraction** from the input image.

| Component | Function |
|-----------|----------|
| **Conv Stem** | Initial convolution layers to downsample and extract low-level features (edges, textures) |
| **C2f Blocks** | Cross Stage Partial blocks with bottleneck layers. These process features at multiple scales while keeping computation efficient through partial channel splitting |
| **SPPF** (Spatial Pyramid Pooling - Fast) | Applies max pooling at multiple kernel sizes (5×5, 9×9, 13×13) to capture multi-scale context without losing spatial information |

**Why CSPDarknet?** It achieves an excellent balance between accuracy and speed. The cross-stage partial design reduces computation by ~20% compared to standard ResNet while maintaining rich gradient flow.

#### 🔶 Neck — PAN-FPN (Path Aggregation Network + Feature Pyramid Network)

The neck **fuses features from different scales** to ensure the model can detect both small and large polyps.

- **FPN (top-down path)**: Passes high-level semantic information to lower layers
- **PAN (bottom-up path)**: Passes fine-grained localization information to higher layers
- **C2f Fusion blocks**: Blend features from adjacent levels

**Why PAN-FPN?** Nasal polyps vary greatly in size. PAN-FPN ensures the model builds a rich, multi-scale feature representation — small polyps are detected using high-resolution feature maps, while large ones use low-resolution maps with bigger receptive fields.

#### 🔴 Detection Head — Decoupled Anchor-Free

YOLOv8 uses a **decoupled head** with separate branches for:

1. **Classification**: Predicts the probability of each class (here, just `polyp`)
2. **Regression**: Predicts bounding box coordinates (x, y, width, height)

**Why decoupled?** Classification and localization are fundamentally different tasks. Shared heads force the network to compromise; decoupled heads let each task optimize independently, improving both accuracy and convergence speed.

**Why anchor-free?** Traditional YOLO versions used pre-defined anchor boxes, which required manual tuning per dataset. YOLOv8 predicts object centers directly, reducing hyperparameters and improving generalization.

### 4.4 Loss Functions

YOLOv8 uses three loss components during training:

| Loss | Weight | Purpose |
|------|--------|---------|
| **Box Loss** (CIoU) | 7.5 | Measures how well predicted boxes overlap with ground truth. CIoU considers overlap area, center distance, and aspect ratio |
| **Classification Loss** (BCE) | 0.5 | Binary cross-entropy for class predictions |
| **Distribution Focal Loss** (DFL) | 1.5 | Refines bounding box precision by learning a distribution over possible boundary locations rather than a single regression target |

**Total Loss** = 7.5 × Box Loss + 0.5 × Cls Loss + 1.5 × DFL Loss

### 4.5 Training Strategy

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Pretrained weights** | `yolov8n.pt` (COCO) | Transfer learning — leverages features learned from 330K+ images across 80 categories. The low-level features (edges, textures) transfer well to medical imaging |
| **Model variant** | YOLOv8**n** (nano) | Smallest variant with 3.0M parameters. Chosen for fast training on CPU and to avoid overfitting on a small dataset |
| **Epochs** | 50 | Sufficient for convergence on this dataset size; early stopping with patience=20 prevents overfitting |
| **Batch size** | 16 | Balances gradient stability with memory usage |
| **Image size** | 640×640 | Standard YOLO input; matches the dataset's pre-processing |
| **Optimizer** | Auto (SGD) | Ultralytics auto-selects SGD with momentum=0.937, weight_decay=0.0005 |
| **Learning rate** | 0.01 → 0.0001 | Cosine decay from initial lr=0.01 to final lr=0.01×lrf |
| **Warmup** | 3 epochs | Gradually increases lr from 0 to avoid early instability |
| **Mosaic augmentation** | ON (first 40 epochs) | Combines 4 training images into one, improving small-object detection. Disabled for the last 10 epochs (close_mosaic=10) to fine-tune on clean images |
| **Patience** | 20 epochs | Early stopping — halts training if validation mAP doesn't improve for 20 consecutive epochs |

### 4.6 Why YOLOv8 Over Other Algorithms?

| Algorithm | Pros | Cons | Why Not |
|-----------|------|------|---------|
| **Faster R-CNN** | Very accurate, strong on small objects | Slow (two-stage), complex pipeline | Overkill for a single-class task; too slow for real-time web inference |
| **SSD** | Real-time speed | Lower accuracy on small objects | YOLOv8 is both faster and more accurate |
| **YOLOv5** | Proven, large community | Anchor-based, older architecture | YOLOv8 is the direct successor with better accuracy |
| **DETR** | Transformer-based, elegant | Requires very long training, large datasets | Not suitable for 450-image datasets |
| **YOLOv8** ✅ | Anchor-free, decoupled head, state-of-the-art accuracy, single API | — | Perfect balance of accuracy, speed, and ease of use |

---

## 5. Model Architecture Diagram

```mermaid
graph TB
    subgraph INPUT["📥 Input Pipeline"]
        IMG["CT Scan Image<br/>640 × 640 × 3 RGB"]
        AUG["Augmentations<br/>(Mosaic, Flip, Scale, HSV)"]
        IMG --> AUG
    end

    subgraph BACKBONE["🔷 Backbone: CSPDarknet53"]
        direction TB
        S0["Stem Conv: 3→16, k=3, s=2"]
        S1["Stage 1: Conv 16→32 + C2f<br/>Output: 320×320"]
        S2["Stage 2: Conv 32→64 + C2f<br/>Output: 160×160"]
        S3["Stage 3: Conv 64→128 + C2f<br/>Output: 80×80"]
        S4["Stage 4: Conv 128→256 + C2f<br/>Output: 40×40"]
        SPPF["SPPF: MaxPool(5,9,13) + Conv<br/>Output: 20×20"]

        S0 --> S1 --> S2 --> S3 --> S4 --> SPPF
    end

    subgraph NECK["🔶 Neck: PAN-FPN"]
        direction TB
        UP1["Upsample 20→40 + Concat(S3)"]
        F1["C2f Fusion Block"]
        UP2["Upsample 40→80 + Concat(S2)"]
        F2["C2f Fusion Block"]
        DN1["Conv Downsample 80→40 + Concat"]
        F3["C2f Fusion Block"]
        DN2["Conv Downsample 40→20 + Concat"]
        F4["C2f Fusion Block"]

        UP1 --> F1 --> UP2 --> F2
        F2 --> DN1 --> F3 --> DN2 --> F4
    end

    subgraph HEAD["🔴 Decoupled Detection Head"]
        direction LR
        CLS["Classification Branch<br/>Conv → Conv → Sigmoid<br/>Output: P(polyp)"]
        REG["Regression Branch<br/>Conv → Conv → DFL<br/>Output: (x, y, w, h)"]
    end

    subgraph POST["📤 Post-Processing"]
        NMS["Non-Maximum Suppression<br/>IoU threshold = 0.7"]
        OUT["Final Detections<br/>BBox + Confidence + Class"]
        NMS --> OUT
    end

    AUG --> S0
    SPPF --> UP1
    S3 -.->|skip| UP1
    S2 -.->|skip| UP2
    F4 --> CLS
    F4 --> REG
    F2 --> CLS
    F2 --> REG
    CLS --> NMS
    REG --> NMS

    style INPUT fill:#1a1a2e,stroke:#38bdf8,color:#e2e8f0
    style BACKBONE fill:#0f172a,stroke:#6366f1,color:#e2e8f0
    style NECK fill:#0f172a,stroke:#f59e0b,color:#e2e8f0
    style HEAD fill:#0f172a,stroke:#ef4444,color:#e2e8f0
    style POST fill:#1a1a2e,stroke:#10b981,color:#e2e8f0
```

### Model Summary (YOLOv8n)

| Metric | Value |
|--------|-------|
| **Layers** | 73 (fused) |
| **Parameters** | 3,005,843 (~3.0M) |
| **GFLOPs** | 8.1 |
| **Inference speed** | ~60ms per image (CPU, i5-11400H) |

---

## 6. Training Results & Metrics

### Final Best Model Performance (Epoch 44)

| Metric | Value | Meaning |
|--------|-------|---------|
| **Precision** | **0.919** (91.9%) | Of all detections the model made, 91.9% were actual polyps (low false positives) |
| **Recall** | **0.905** (90.5%) | Of all actual polyps in the images, the model found 90.5% of them (low false negatives) |
| **mAP50** | **0.957** (95.7%) | Mean Average Precision at IoU ≥ 0.50 — the primary detection metric. 95.7% indicates excellent localization |
| **mAP50-95** | **0.743** (74.3%) | Mean AP averaged across IoU thresholds 0.50–0.95. A stricter metric measuring bounding box tightness |

### What These Metrics Mean

- **Precision = TP / (TP + FP)**: A high precision (91.9%) means the model rarely flags healthy tissue as a polyp — critical in medical applications to avoid unnecessary alarm.
- **Recall = TP / (TP + FN)**: A high recall (90.5%) means the model catches most polyps — critical to avoid missing actual pathology.
- **mAP50**: At IoU ≥ 0.50 (i.e., predicted box overlaps ≥ 50% with ground truth), the model achieves 95.7% average precision. This is the **most commonly reported metric** for object detection.
- **mAP50-95**: Averages AP at IoU thresholds from 0.50 to 0.95 in steps of 0.05. The 74.3% score shows the model's bounding boxes are generally tight but could improve at very strict overlap requirements.

### Training Curves

![Training Results](docs/results.png)

### Precision-Recall Curve

![PR Curve](docs/BoxPR_curve.png)

### F1-Confidence Curve

![F1 Curve](docs/BoxF1_curve.png)

### Confusion Matrix

![Confusion Matrix](docs/confusion_matrix.png)

![Normalized Confusion Matrix](docs/confusion_matrix_normalized.png)

### Validation Predictions

![Validation Predictions](docs/val_predictions.jpg)

### Training Progression (Key Epochs)

| Epoch | Box Loss | Cls Loss | Precision | Recall | mAP50 | mAP50-95 |
|-------|----------|----------|-----------|--------|-------|----------|
| 1     | 1.224    | 2.708    | 0.005     | 1.000  | 0.461 | 0.279    |
| 10    | 0.954    | 1.072    | 0.466     | 0.381  | 0.434 | 0.273    |
| 20    | 0.786    | 0.749    | 0.806     | 0.833  | 0.854 | 0.605    |
| 30    | 0.677    | 0.592    | 0.816     | 0.738  | 0.823 | 0.592    |
| 40    | 0.590    | 0.470    | 0.860     | 0.738  | 0.859 | 0.659    |
| **44**| **0.431**| **0.331**| **0.919** | **0.905** | **0.957** | **0.743** |
| 50    | 0.385    | 0.298    | 0.937     | 0.810  | 0.927 | 0.708    |

> **Note**: The best model was saved at epoch 44, not 50. After epoch 44, validation mAP slightly decreased — a sign of mild overfitting. The early stopping mechanism (patience=20) allowed training to continue to epoch 50 since the gap was within tolerance, but the best checkpoint was correctly preserved.

---

## 7. End-to-End System Architecture

```mermaid
graph LR
    subgraph User["👤 User"]
        BROWSER["Web Browser<br/>React Frontend<br/>localhost:5173"]
    end

    subgraph Backend["⚙️ FastAPI Server"]
        API["POST /predict<br/>Accept image + confidence"]
        MODEL["YOLOv8n Model<br/>(best.pt, 3M params)"]
        API -->|"Image bytes"| MODEL
        MODEL -->|"Detections + Annotated Image"| API
    end

    subgraph Training["🏋️ Training Pipeline"]
        TRAIN["train.py<br/>50 epochs, batch 16"]
        EVAL["evaluate.py<br/>mAP, precision, recall"]
        PRED["predict.py<br/>Single image inference"]
        TRAIN -->|"best.pt"| MODEL
    end

    BROWSER -->|"Upload CT Scan"| API
    API -->|"JSON + Base64 Image"| BROWSER

    style User fill:#1e293b,stroke:#38bdf8,color:#e2e8f0
    style Backend fill:#1e293b,stroke:#6366f1,color:#e2e8f0
    style Training fill:#1e293b,stroke:#10b981,color:#e2e8f0
```

---

## 8. Summary

| Aspect | Details |
|--------|---------|
| **Problem** | Automated detection of nasal polyps in CT scans |
| **Model** | YOLOv8n (nano) — 3M parameters, anchor-free |
| **Dataset** | 450 images (390 train, 30 val, 30 test), 1 class |
| **Best Precision** | 91.9% |
| **Best Recall** | 90.5% |
| **Best mAP50** | 95.7% |
| **Best mAP50-95** | 74.3% |
| **Inference speed** | ~60ms/image on CPU |
| **Deployment** | FastAPI backend + React frontend |

The model demonstrates strong performance for a nano-sized architecture trained on a relatively small dataset, validating that YOLOv8 with transfer learning is an effective approach for medical object detection tasks. The high precision (91.9%) and recall (90.5%) make it suitable as a **clinical decision-support tool**, though it should not replace expert radiologist evaluation.

---

*Document generated on March 26, 2026*
