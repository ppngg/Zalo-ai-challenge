# Training Code – AeroEyes Zalo AI Challenge 2025

This folder contains the full training pipeline used to train the YOLO11-based drone detector for the AeroEyes Challenge.  
The scripts here are provided to satisfy BTC requirements for reproducibility.  
Model training was executed on external GPU cloud services (Hiring AI Services), while inference is handled inside the Docker image.

---

## 📌 Overview

The training approach uses:

- **YOLO11n** as the base model (`ultralytics` library)
- **Weighted Boxes Fusion** for multi-model ensemble during inference
- Custom dataset constructed from the competition's `observing/train` directory
- Standard YOLO-format dataset building pipeline
- Heavy data augmentation (degrees, shear, mixup, scaling)
- Train/val split generated automatically from annotations

---

## 📂 Files

### **`yolo11_training.py`**
This is the complete training script.  
It performs:

1. **Dataset Construction**
   - Loads `annotations.json`
   - Reads all drone videos under `observing/train/samples`
   - Extracts frames according to annotated bounding boxes
   - Converts each bounding box to YOLO TXT format  
   - Saves into:
     ```
     yolo_dataset/images/train/
     yolo_dataset/images/val/
     yolo_dataset/labels/train/
     yolo_dataset/labels/val/
     ```
   - Generates a `dataset.yaml` with class definitions

2. **Model Training**
   - Loads YOLO11n pretrained weights
   - Trains for 50+ epochs on 640×640 resolution
   - Applies augmentation:
     - Mixup
     - Random degree rotation
     - Shear
     - Intensity jitter
   - Saves model checkpoints (e.g., `best.pt`, `last.pt`)

3. **Output**
   - Model weights exported to:
     ```
     /saved_models/best.pt
     /saved_models/last.pt
     ```

> **Note:** BTC servers do not run training; this script is included only for reproducibility.

---

## 🖥 Training Environment

Training was executed **on external GPU cloud service (Hiring AI Services)** using:

- NVIDIA A100 / V100 / T4 GPU (depending on session)
- Python 3.10
- Ultralytics YOLO v8/v11
- CUDA-enabled PyTorch 1.12+

---

## ☁ Dataset & Artifacts Hosting (Optional)

The trained model weights used for inference are stored in:

