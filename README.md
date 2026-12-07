# 🎯 Multi-Task CNN: Joint Digit Classification & Object Localization

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Functional_API-D00000?logo=keras&logoColor=white)

An end-to-end **Multi-Task Deep Learning** model built with the Keras Functional API that simultaneously solves **image classification** (identifying handwritten digits `0–9`) and **object localization** (regressing exact `[xmin, ymin, xmax, ymax]` bounding box coordinates) on randomized `75x75` spatial canvases.

---

## 📈 Model Performance (20 Epochs)
Trained using a joint multi-objective loss function (`Sparse Categorical Cross-Entropy` + `Mean Squared Error`), the network achieved strong convergence across both tasks:

* **Validation Classification Accuracy:** **94.79%** (Peak) / **94.61%** (Final)
* **Validation Bounding Box MSE:** Dropped from **6.1404** (Epoch 1) down to **0.1213** (Best)
* **Lightweight Footprint:** Only **426,638 trainable parameters** (`1.63 MB`), enabling fast CPU/GPU inference.

---

## 🏗️ Dual-Head Network Architecture

```text
                       ┌──▶ Dense(10, Softmax)  ──▶ Digit Class Prediction (0–9)
Input (75x75x1) ──▶ [3x Conv2D + AvgPool] ──▶ Flatten ──▶ Dense(128, ReLU)
                       └──▶ Dense(4, Linear)    ──▶ Bounding Box [xmin, ymin, xmax, ymax]