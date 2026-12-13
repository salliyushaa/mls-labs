# Individual Project Proposal: Lightweight Real-Time Plant Disease Classification for Edge Devices

**Student Name:** Saliya Komilova  
**Student ID:** 73399  

## 1. Problem Statement
Early detection of crop diseases is critical for minimizing agricultural losses, yet farmers in remote areas often lack reliable internet connectivity. The goal of this project is to build and optimize a compact deep learning model capable of classifying leaf diseases directly on low-power mobile or edge hardware in real time without cloud dependency.

## 2. Dataset
* **Name:** PlantVillage Dataset (RGB leaf images)
* **Size & Structure:** ~54,300 RGB images across 38 classes (healthy and diseased leaves of 14 crop species).
* **Splits:** 80% Train / 10% Validation / 10% Test using a fixed random seed (`42`) for reproducibility.

## 3. Success Metric
* **Primary Metric:** Top-1 Classification Accuracy $\ge 92.0\%$ on the test set.
* **Secondary Metric:** Macro F1-Score $\ge 0.90$.

## 4. Deployment Constraints
The exported model (ONNX / TFLite) must strictly satisfy:
* **Inference Latency:** $\le 50\text{ ms}$ per single image (batch size = 1) on target CPU hardware.
* **Model Size:** $\le 5\text{ MB}$ on disk.

## 5. Planned Optimization Strategy
Starting from a lightweight CNN baseline, the following pipeline will be applied:
1. **Knowledge Distillation:** Distill knowledge from a larger Teacher model (ResNet-50) into a compact Student network to preserve accuracy.
2. **Structured Pruning:** Remove 20–30% of low-magnitude convolutional channels followed by fine-tuning to reduce FLOPs.
3. **Post-Training Quantization (INT8):** Convert FP32 weights to INT8 to compress the model size by ~4× (under $5\text{ MB}$) and keep inference latency below $50\text{ ms}$.