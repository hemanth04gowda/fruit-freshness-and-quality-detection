<<<<<<< HEAD
# 🍏 Fruit Freshness Detection & USDA Quality Grading System

An industrial-grade computer vision and edge deep-learning solution for automated fruit quality inspection, freshness grading, and blemish quantification adhering strictly to **USDA Fresh Market Fruit Standards (Title 7 CFR Part 51)**.

---

## 🏛 System Architecture

```
fruit_grading_system/
├── config.py                 # USDA grade tolerances, colorimetry & edge parameters
├── core/
│   ├── preprocessor.py       # Dual-space (Lab + Otsu) fruit foreground segmentation
│   ├── color_analyzer.py     # HSV histograms, Ripening Index & CIE L*a*b* Browning Index
│   ├── contour_analyzer.py   # Curvature-normalized defect segmentation & morphological wrinkling
│   ├── usda_grader.py        # Regulatory engine evaluating 7 CFR § 51.300 standards
│   └── classifier.py         # Dual-backend (PyTorch MobileNetV3 / TensorFlow Keras) inference
├── data/
│   └── augmentor.py          # Packhouse & grocery environment synthetic perturbations
├── edge/
│   ├── stream_processor.py   # Multi-threaded webcam pipeline with real-time HUD overlay
│   └── export_edge.py        # TorchScript, ONNX, and TFLite (FP16/INT8) export utilities
├── tests/
│   └── test_pipeline.py      # Automated unit & integration verification suite
└── run_demo.py               # CLI runner for static inspection, webcam HUD, and data augmentation
```

---

## 🔬 Core Algorithms & Mathematical Formulations

### 1. Colorimetry & Physiological Indices
* **Ripening Index ($RI$):**
  Quantifies chlorophyll degradation to carotenoid/anthocyanin ratio:
  $$RI = \frac{N_{\text{Yellow/Red Pixels}}}{N_{\text{Green Pixels}} + N_{\text{Yellow/Red Pixels}} + \epsilon}$$
  * $0.0 \le RI < 0.35$: Unripe / Immature
  * $0.35 \le RI < 0.75$: Semi-Ripe / Turning
  * $0.75 \le RI \le 1.0$: Fully Ripe / Table-Ready

* **CIE $L^*a^*b^*$ Browning Index ($BI$):**
  Calculated following standard food colorimetry (Maskan, 2001 & Buera et al.):
  $$x = \frac{a^* + 1.75 L^*}{5.645 L^* + a^* - 3.012 b^*}, \quad BI = \frac{100(x - 0.31)}{0.17}$$

### 2. Morphological Descriptors & Defect Quantification
* **Solidity & Circularity:**
  $$\text{Solidity} = \frac{\text{Contour Area}}{\text{Convex Hull Area}}, \quad \text{Circularity} = 4\pi \frac{\text{Area}}{\text{Perimeter}^2}$$
* **Curvature-Normalized Defect Segmentation:**
  Applies Gaussian surface curvature equalization on $L^*$ space, padding the outer background with the median fruit luminance to eliminate boundary bleed:
  $$\Delta = \text{GaussianBlur}(L^*_{\text{norm}}, (31, 31)) - L^*_{\text{norm}}$$
  $$\text{Blemish Area Ratio} = \frac{\sum \text{Defect Areas}}{\text{Fruit Area}} \times 100\%$$
* **Shrinkage & Desiccation Index:**
  Fuses high-frequency Laplacian surface roughness with perimeter perturbation:
  $$\text{Shrinkage Index} = 0.6 \cdot \text{Var}_{\text{norm}}(\nabla^2 I_{\text{fruit}}) + 0.4 \cdot \left(\frac{\text{Perimeter}}{\text{Hull Perimeter}} - 1\right)$$

---

## 📜 USDA Fresh Market Fruit Standards (7 CFR Part 51)

| Grade | Max Surface Blemish (%) | Max Decay / Rot (%) | Min Solidity | Min Circularity | Marketability |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U.S. Extra Fancy** | $\le 3.0\%$ | $0.0\%$ (Zero-Tolerance) | $\ge 0.95$ | $\ge 0.82$ | Premium Fresh Market |
| **U.S. Fancy** | $\le 7.0\%$ | $\le 0.5\%$ | $\ge 0.91$ | $\ge 0.75$ | Commercial Fresh Retail |
| **U.S. No. 1** | $\le 15.0\%$ | $\le 1.0\%$ | $\ge 0.86$ | $\ge 0.68$ | Supermarket Standard |
| **U.S. Utility** | $\le 25.0\%$ | $\le 2.0\%$ | $\ge 0.76$ | $\ge 0.55$ | Discount / Foodservice |
| **Cull / Substandard**| $> 25.0\%$ | Active rot / decay breakdown | $< 0.76$ | $< 0.55$ | Reject / Composting |

---

## 🚀 Quickstart & Usage

### 1. Static Image Quality Inspection
Inspect an individual fruit image and generate an official regulatory report:
```bash
python fruit_grading_system/run_demo.py --image "sample_apple.jpg" --output "inspection_result.jpg"
```

### 2. Real-Time Edge Webcam Stream (with Visual HUD)
Runs multi-threaded non-blocking capture with live overlay:
```bash
python fruit_grading_system/run_demo.py --webcam --camera-id 0
```
*Press `q` or `ESC` to exit.*

### 3. Packhouse & Grocery Data Augmentation
Simulates realistic warehouse conditions (sodium lights, shadows, misting glare, conveyor clutter):
```bash
python fruit_grading_system/run_demo.py --augment-demo --image "sample_apple.jpg" --aug-output-dir "augmented_samples"
```

### 4. Running Verification Test Suite
```bash
python -m unittest fruit_grading_system/tests/test_pipeline.py
```
=======
# fruit-freshness-and-quality-detection
Fruit freshness detection and quality grading using computer vision and deep learning
>>>>>>> b73ec5a93534fb7d26cfb12fe7702c175705641f
