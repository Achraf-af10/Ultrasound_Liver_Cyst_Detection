# 🩺 Ultrasound Liver Cyst Detection

> A classical image processing pipeline for automatic detection and morphological analysis of liver cysts in ultrasound images — using OpenCV, CLAHE enhancement, Otsu thresholding, and connected component analysis.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

Liver cysts are fluid-filled structures that appear as hypoechoic (dark) regions in ultrasound imaging. This project implements a fully classical — no deep learning — image processing pipeline to:

- Enhance ultrasound image contrast using **CLAHE**
- Suppress speckle noise via **Gaussian smoothing**
- Segment cyst regions using **Otsu's adaptive thresholding**
- Refine segmentation with **morphological opening and closing**
- Detect and label regions via **connected component analysis**
- Extract quantitative shape descriptors: **Area**, **Perimeter**, **Circularity**
- Export results as annotated images and a structured **CSV metrics file**

The pipeline was applied to **6 ultrasound images**, producing **64 detected regions** with full morphological characterization.

---

## 🗂️ Project Structure

```
Ultrasound_Liver_Cyst_Detection/
│
├── data/                            # Input ultrasound images
│   ├── img_001.png
│   ├── img_002.png
│   ├── img_003.png
│   ├── img_004.png
│   ├── img_005.png
│   └── img_006.png
│
├── results/
│   ├── images/
│   │   └── final_detection/         # Annotated output images
│   │       ├── img_001_detected.png
│   │       ├── img_002_detected.png
│   │       ├── img_003_detected.png
│   │       ├── img_004_detected.png
│   │       ├── img_005_detected.png
│   │       └── img_006_detected.png
│   └── metrics/
│       └── features.csv             # Extracted morphological features (64 rows)
│
├── report/
│   └── references.bib               # Bibliography
├── src/                             # Additional modules
│
├── main.py                          # Main processing pipeline
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## ⚙️ Processing Pipeline

Each image goes through the following sequential stages:

```
Input Image
    │
    ▼
Grayscale Conversion
    │
    ▼
CLAHE Enhancement         ← clipLimit=2.0, tileGridSize=(8,8)
    │
    ▼
Gaussian Blur (5×5)       ← σ=1.0, speckle noise reduction
    │
    ▼
Otsu Thresholding         ← Adaptive binarization (inverted)
    │
    ▼
Morphological Opening     ← Elliptical kernel (5×5), 1 iteration
Morphological Closing     ← Elliptical kernel (5×5), 1 iteration
    │
    ▼
Connected Components      ← Filter regions: Area ≥ 50 px²
    │
    ▼
Feature Extraction        ← Area, Perimeter, Circularity per region
    │
    ▼
Result Overlay + CSV Export
```

> For the **first image processed**, the pipeline also generates a 6-panel pipeline visualization and a 7-method filter comparison figure.

---

## 📊 Output Metrics (CSV)

Each detected region is recorded with the following descriptors:

| Field         | Description                                              |
|---------------|----------------------------------------------------------|
| `image`       | Source filename                                          |
| `Contour_ID`  | Connected component index                                |
| `Area`        | Region area in pixels²                                   |
| `Perimeter`   | Contour perimeter in pixels                              |
| `Circularity` | Roundness score — `4π·Area / Perimeter²` ∈ [0, 1]       |

A circularity of **1.0** indicates a perfect circle (ideal cyst shape). Values close to 0 indicate elongated or irregular shapes.

### Sample results (from `features.csv`)

| image       | Contour_ID | Area  | Perimeter   | Circularity |
|-------------|------------|-------|-------------|-------------|
| img_001.png | 1          | 23113 | 51086.35    | 0.000111    |
| img_001.png | 2          | 12330 | 25208.02    | 0.000244    |
| img_002.png | 1          | 36286 | 134570.19   | 0.0000252   |
| img_003.png | 2          | 17977 | 37076.63    | 0.000164    |
| img_004.png | 12         | 3031  | 6698.69     | 0.000849    |
| img_006.png | 3          | 10206 | 22756.31    | 0.000248    |

> **64 regions** detected across 6 images. Large low-circularity regions typically correspond to the main cyst body; smaller high-circularity ones correspond to secondary rounded structures.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Achraf-af10/Ultrasound_Liver_Cyst_Detection.git
cd Ultrasound_Liver_Cyst_Detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your images

Place your ultrasound images (`.png`, `.jpg`, `.jpeg`) inside the `data/` folder.

### 5. Run the pipeline

```bash
python main.py
```

Annotated images will be saved to `results/images/final_detection/` and morphological metrics to `results/metrics/features.csv`.

---

## 🧪 Dependencies

| Package         | Role                                        |
|-----------------|---------------------------------------------|
| `opencv-python` | Image I/O, filtering, morphology, rendering |
| `numpy`         | Array and numerical operations              |
| `matplotlib`    | Pipeline and filter visualization           |
| `scikit-image`  | Additional image processing utilities       |

---

## 🖼️ Visualization

When run on the first image, the pipeline displays two interactive figures:

**Figure 1 — Processing pipeline (6 panels)**

| Original | CLAHE | Gaussian Blur | Otsu | Final Mask | Detection |
|----------|-------|---------------|------|------------|-----------|

**Figure 2 — Filter & threshold comparison (7 methods)**

| Original | CLAHE | Hist. Eq. | Gaussian | Median | Otsu | Fixed |
|----------|-------|-----------|----------|--------|------|-------|

---

## 🔬 Medical Context

Liver cysts are benign fluid-filled cavities in most cases, but can be pathological (e.g., hydatid cysts, polycystic liver disease). Ultrasound is the standard first-line imaging modality due to its accessibility, low cost, and real-time capability. Automated analysis tools can assist clinicians by providing reproducible, quantitative measurements without manual delineation.

---

## ⚙️ Configuration

Key parameters at the top of `main.py`:

```python
INPUT_FOLDER         = "data/"                             # Input directory
OUTPUT_IMAGE_FOLDER  = "results/images/final_detection/"   # Annotated outputs
OUTPUT_CSV           = "results/metrics/features.csv"      # CSV metrics
MIN_AREA             = 50                                   # Min region size (px²)
```

---

## 👤 Author

**Achraf AHMED FOUATIH**  
Engineering Student — Robotics Specialty  
Polytech Dijon 
