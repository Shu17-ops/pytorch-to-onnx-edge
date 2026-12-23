# PyTorch to ONNX Runtime: Edge 1D-CNN Signal Classification Benchmark

> **Evaluating graph optimization, FP32-to-INT8 quantization overhead, and sub-millisecond inference latency on x86 CPU for ECE waveform/sensor classification.**

## 🎯 Engineering Objective
To deploy neural networks on resource-constrained edge processors, models trained in PyTorch must be exported into hardware-neutral **ONNX** computation graphs. This project benchmarks a 1D Convolutional Neural Network (1D-CNN) processing 1,024-sample signal frames across **PyTorch (`FP32`)**, **ONNX Runtime (`FP32`)**, and **ONNX Runtime (`INT8`)**.

## 📊 Measured Edge Benchmarks (500-Run Average on BOSS Linux CPU)
| Runtime & Precision | Model Size | Avg Latency / Frame | Speedup vs. PyTorch | Max Output Drift |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch (`FP32`)** | Baseline | 1.132 ms | 1.00× | — |
| **ONNX Runtime (`FP32`)** | **13.86 KB** | **0.606 ms** | **1.87× faster** | 0.000000 |
| **ONNX Runtime (`INT8`)** | 15.83 KB | 0.880 ms | 1.29× faster | **0.000829** |

## 💡 Key Hardware Insights
1. **Graph Fusion Speedup (`1.87×`):** ONNX Runtime eliminates Python framework overhead and fuses operators, cutting per-frame latency from `1.132 ms` down to `0.606 ms` (~1,650 frames/sec).
2. **Small-Model Quantization Overhead:** On ultra-compact models (<20 KB), dynamic `INT8` quantization adds `QuantizeLinear`/`DequantizeLinear` nodes (~2 KB metadata + scaling math), making `ONNX FP32` both smaller and faster than `INT8` while preserving near-identical numerical accuracy (`0.000829` max drift).

## 🚀 How to Reproduce
    pip install -r requirements.txt
    python export_and_benchmark.py
