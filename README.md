# Deepfake-Detection
# 🔍 Deepfake Detection Using CNN & Noise Fingerprint Analysis

> A lightweight deep learning system that detects AI-generated images by analyzing **camera sensor noise fingerprints** — achieving **95% accuracy** with only 3 convolutional layers.

📄 **[Read the Research Paper](./paper.pdf)**

---

## 🧠 How It Works

Most deepfake detectors look at faces or colors. We look at something invisible to the human eye — **sensor noise**.

Real cameras leave a unique noise "fingerprint" in every photo they take (called **PRNU – Photo Response Non-Uniformity**). AI-generated images have no camera, so they have no real fingerprint.

Our pipeline exploits this fundamental difference:

```
Input Image
    ↓
[1] Gaussian Blur (5×5 kernel)       → removes scene content
    ↓
[2] Noise Residual = Original - Blur  → isolates sensor fingerprint
    ↓
[3] Contrast Enhancement (α = 1.5)   → amplifies faint artifacts
    ↓
[4] CNN Classifier                   → Real or Fake?
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Overall Accuracy | **95.0%** |
| Fake Precision | **0.97** |
| Fake Recall | **0.93** |
| F1-Score | **0.95** |
| Inference Time (CPU) | **8–12 ms** |
| Parameters | **~16.8M** |

### Confusion Matrix (21,027 images)

|  | Predicted Real | Predicted Fake |
|--|---------------|----------------|
| **Actual Real** | 10,156 ✅ | 348 ❌ |
| **Actual Fake** | 773 ❌ | 9,750 ✅ |

### Comparison with Baselines

| Method | Input | Accuracy | F1 |
|--------|-------|----------|----|
| Raw RGB CNN | RGB images | 87.2% | 0.86 |
| DCT Frequency | DCT coefficients | 89.4% | 0.89 |
| **Ours** | **Noise residuals** | **95.0%** | **0.95** |

---

## 🏗️ Model Architecture

```
Input (3 × 128 × 128)
→ Conv1 (32 filters, 3×3) + ReLU + MaxPool  →  (32 × 64 × 64)
→ Conv2 (64 filters, 3×3) + ReLU + MaxPool  →  (64 × 32 × 32)
→ Conv3 (128 filters, 3×3) + ReLU + MaxPool →  (128 × 16 × 16)
→ Flatten
→ FC1 (512 units) + ReLU + Dropout(0.6)
→ FC2 (1 unit) → Sigmoid → Real / Fake
```

~1.5× smaller than ResNet-50, with much faster CPU inference.

---

## 📁 Dataset

21,027 images total — nearly perfectly balanced (49.96% real / 50.04% fake)

| Source | Type | Count |
|--------|------|-------|
| Kaggle Deepfake Dataset | Real & Fake | ~6,000 |
| OpenForensics | Real & Fake | ~3,000 |
| FFHQ (Flickr-Faces-HQ) | Real only | ~2,500 |
| Stable Diffusion v1.5 | Fake only | ~2,500 |

---

## ⚙️ Training Details

| Setting | Value |
|---------|-------|
| Optimizer | Adam (lr = 0.0005) |
| Loss | Binary Cross-Entropy |
| Epochs | 20 |
| Batch Size | 32 |
| Train/Val Split | 80% / 20% |
| Hardware | Intel Core i7 CPU, 32GB RAM (no GPU) |
| Time per Epoch | ~1160 seconds |
| Total Training Time | ~6.4 hours |

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/your-username/deepfake-detection.git
cd deepfake-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train.py
```

### 4. Run inference on an image
```bash
python predict.py --image path/to/image.jpg
```

---

## 📦 Requirements

```
torch
torchvision
opencv-python
numpy
Pillow
```

---

## 📄 Research Paper

This project is accompanied by a full research paper:

**"Deepfake Detection Using High-Pass Filtered Noise Residuals and Convolutional Neural Networks"**
*Prof. Vivek Jain, Arush Gupta, Abhas Verma, Arpit Varshney, Ananya Thakur*
*IMS Engineering College, Ghaziabad — 2025*

📥 [Download Paper (PDF)](./paper.pdf)

---

## 🔮 Future Work

- 🎬 **Video deepfake detection** using RNNs/LSTMs for temporal analysis
- 🔥 **Grad-CAM heatmaps** to visualize which regions the model flags
- 🌐 **Browser extension** to flag deepfakes on social media in real-time
- 📱 **Mobile deployment** via model pruning and quantization
- 🧪 **Cross-dataset evaluation** on FaceForensics++ and Celeb-DF

---

## 👥 Authors

- Arush Gupta
- Abhas Verma
- Arpit Varshney
- Ananya Thakur
- Prof. Vivek Jain *(Supervisor)*

*Department of Computer Science & Engineering, IMS Engineering College, Ghaziabad*
