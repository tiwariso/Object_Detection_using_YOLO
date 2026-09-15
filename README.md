# 🚦 Traffic Sign Detection using YOLOv8

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-111111?style=for-the-badge">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
  <img src="https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white">
</p>

<p align="center">
  <b>Real-time traffic sign detection and classification using YOLOv8.</b>
</p>

---

## 📌 Overview

Traffic signs are an essential component of road safety and intelligent transportation systems. This project implements a **deep learning-based object detection system** capable of locating and classifying traffic signs in images.

The system uses **YOLOv8**, a CNN-based object detection architecture implemented through the **Ultralytics framework and PyTorch**.

The model detects traffic signs using:

* 📦 Bounding boxes
* 🏷️ Class labels
* 🎯 Confidence scores

The project demonstrates how modern object detection techniques can be applied to real-world applications such as **autonomous driving and intelligent transportation systems**.

---

## 🎯 Problem Statement

The objective of this project is to develop a deep learning model that can:

1. Detect traffic signs present in an image.
2. Locate each traffic sign using bounding boxes.
3. Classify detected signs into their respective categories.
4. Provide confidence scores for predictions.
5. Perform inference on previously unseen images.

---

## 🧠 Model

### YOLOv8

This project uses the **YOLOv8 Nano (`yolov8n.pt`)** model as the base detector.

YOLO (You Only Look Once) performs object detection by predicting bounding boxes and class probabilities in a single inference process, making it suitable for real-time applications.

### Model Configuration

| Parameter         | Value       |
| ----------------- | ----------- |
| Architecture      | YOLOv8      |
| Model             | YOLOv8n     |
| Number of Classes | 43          |
| Image Size        | 640 × 640   |
| Training Epochs   | 10          |
| Framework         | PyTorch     |
| Implementation    | Ultralytics |

---

## 📂 Dataset

The project uses the **Traffic Sign GTRB Dataset** available on Kaggle.

🔗 **Dataset:**
https://www.kaggle.com/datasets/doganozcan/traffic-sign-gtrb

The dataset is configured with:

```yaml
train: train/images
val: test/images
nc: 43
```

The model is trained to recognize **43 traffic-sign classes**.

---

## 🔄 Project Workflow

```text
                    ┌─────────────────────┐
                    │   Traffic Sign      │
                    │      Dataset        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Dataset Loading &   │
                    │   Preprocessing     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   YOLOv8n Model     │
                    │     Training        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     Validation      │
                    │ Precision / Recall  │
                    │      / mAP           │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Unseen Image       │
                    │     Testing         │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Bounding Boxes +    │
                    │ Labels + Confidence │
                    └─────────────────────┘
```

---

## ⚙️ Implementation

### 1. Install Dependencies

```bash
pip install ultralytics kagglehub
```

### 2. Download Dataset

The notebook uses `kagglehub` to download the dataset:

```python
import kagglehub

path = kagglehub.dataset_download(
    "doganozcan/traffic-sign-gtrb"
)

print("Path to dataset files:", path)
```

### 3. Configure Dataset

A YAML configuration file is created for YOLOv8:

```python
import yaml

data = {
    'train': 'path/to/train/images',
    'val': 'path/to/test/images',
    'nc': 43,
    'names': [str(i) for i in range(43)]
}

with open('data_fixed.yaml', 'w') as f:
    yaml.dump(data, f)
```

### 4. Train YOLOv8

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="data_fixed.yaml",
    epochs=10,
    imgsz=640
)
```

### 5. Evaluate the Model

```python
metrics = model.val()

print(f"Precision : {np.mean(metrics.box.p)*100:.2f}%")
print(f"Recall    : {np.mean(metrics.box.r)*100:.2f}%")
print(f"mAP@50    : {np.mean(metrics.box.map50)*100:.2f}%")
print(f"mAP@50-95 : {np.mean(metrics.box.map)*100:.2f}%")
```

### 6. Test on Unseen Images

```python
model.predict(
    source=image_path,
    save=True,
    conf=0.25
)
```

The predictions are automatically saved by Ultralytics for visualization and further analysis.

---

## 📊 Results

The trained model achieved the following performance:

| Metric       |     Score |
| ------------ | --------: |
| 🎯 Precision | **94.8%** |
| 🔍 Recall    | **95.3%** |
| 📈 mAP@50    | **96.5%** |
| 📊 mAP@50–95 | **90.8%** |

These results demonstrate that the model can detect and classify traffic signs with high accuracy.

---

## 🖼️ Detection Output

The model produces predictions containing:

```text
Traffic Sign Image
        │
        ▼
     YOLOv8
        │
        ├── Bounding Box
        ├── Class Label
        └── Confidence Score
```

Example prediction format:

```text
Class: Traffic Sign
Confidence: 0.95
Bounding Box: [x1, y1, x2, y2]
```

> Add your actual prediction screenshots/GIFs here to make the repository visually stronger.

---

## 🛠️ Technologies Used

| Technology      | Purpose                 |
| --------------- | ----------------------- |
| 🐍 Python       | Programming             |
| 🔥 PyTorch      | Deep Learning Framework |
| ⚡ YOLOv8        | Object Detection        |
| 👁️ OpenCV      | Image Processing        |
| ☁️ Google Colab | Model Training          |
| 📦 KaggleHub    | Dataset Download        |

These technologies correspond to the tools used in the project implementation.

---

## 📁 Project Structure

```text
Traffic-Sign-Detection-YOLOv8/
│
├── 📓 C3_42_Siddharth_Tiwari_Deep_Learning_project.ipynb
├── 📄 README.md
├── ⚙️ data_fixed.yaml
│
├── 📂 runs/
│   └── detect/
│       └── train/
│           └── weights/
│               ├── best.pt
│               └── last.pt
│
└── 📂 results/
    └── detection_outputs/
```

> The `runs/` and model-weight files may be generated after training rather than being included in the initial repository.

---

## 🚀 How to Run

### Option 1 — Google Colab

1. Open the `.ipynb` notebook.
2. Upload it to Google Colab.
3. Install the required dependencies.
4. Run the notebook cells sequentially.
5. Download the dataset using KaggleHub.
6. Train the YOLOv8 model.
7. Evaluate the model.
8. Test the model on unseen traffic-sign images.

### Option 2 — Local Environment

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Traffic-Sign-Detection-YOLOv8.git

cd Traffic-Sign-Detection-YOLOv8
```

Install dependencies:

```bash
pip install ultralytics kagglehub numpy opencv-python pyyaml
```

Then open the notebook:

```bash
jupyter notebook
```

---

## 🔮 Future Improvements

The current implementation can be extended in several ways:

* 🚦 Train for more epochs for improved generalization
* 🧠 Experiment with YOLOv8m / YOLOv8l models
* 📷 Add real-time webcam detection
* 🎥 Extend detection to real-time video
* 📱 Deploy the model to Android/mobile devices
* ⚡ Optimize the model for edge devices
* 🌍 Add support for additional traffic-sign datasets
* 📊 Perform detailed per-class performance analysis
* 🔧 Tune confidence thresholds and augmentation parameters

---

## 🌍 Real-World Applications

Traffic-sign detection has applications in:

* 🚗 Autonomous driving
* 🛣️ Advanced Driver Assistance Systems (ADAS)
* 🚦 Intelligent transportation systems
* 📹 Road monitoring
* 🗺️ Smart-city infrastructure
* 🚘 Driver assistance applications

The project specifically demonstrates the usefulness of CNN-based object detection for real-world applications such as autonomous driving.

---

## 👨‍💻 Author

### Siddharth Tiwari

**CSE – Data Science**
**Section:** C
**Roll No.:** 42

---

## 📜 License

This project is intended for **educational and academic purposes**.

Dataset licensing and usage conditions are subject to the original dataset provider.

---

<p align="center">
  ⭐ If you found this project useful, consider giving the repository a star!
</p>

<p align="center">
  <b>Built with Python • PyTorch • YOLOv8 • Computer Vision</b>
</p>
