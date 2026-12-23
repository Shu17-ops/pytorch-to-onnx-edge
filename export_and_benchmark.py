import os, time, numpy as np, torch, torch.nn as nn, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

# 1. Define a compact 1D-CNN for ECE Signal / Waveform Classification
class SignalCNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 4)
        )
    def forward(self, x):
        return self.net(x)

torch.manual_seed(42)
model = SignalCNN1D().eval()
dummy_input = torch.randn(1, 1, 1024)  # 1024-sample sensor/RF signal frame

# 2. Export PyTorch -> ONNX (FP32)
fp32_path = "signal_cnn_fp32.onnx"
int8_path = "signal_cnn_int8.onnx"
torch.onnx.export(model, dummy_input, fp32_path, input_names=["signal"], output_names=["logits"], opset_version=17)

# 3. Quantize ONNX FP32 -> ONNX INT8
quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)

# 4. Benchmark Latency & Output Accuracy (500 inference runs)
def bench_pytorch(m, x, runs=500):
    with torch.no_grad():
        for _ in range(20): _ = m(x)
        t0 = time.perf_counter()
        for _ in range(runs): out = m(x)
        ms = ((time.perf_counter() - t0) / runs) * 1000
    return ms, out.numpy()

def bench_onnx(path, x_np, runs=500):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for _ in range(20): _ = sess.run(None, {"signal": x_np})
    t0 = time.perf_counter()
    for _ in range(runs): out = sess.run(None, {"signal": x_np})[0]
    ms = ((time.perf_counter() - t0) / runs) * 1000
    return ms, out

pt_ms, pt_out = bench_pytorch(model, dummy_input)
onnx_fp32_ms, fp32_out = bench_onnx(fp32_path, dummy_input.numpy())
onnx_int8_ms, int8_out = bench_onnx(int8_path, dummy_input.numpy())

fp32_kb = os.path.getsize(fp32_path) / 1024
int8_kb = os.path.getsize(int8_path) / 1024
max_diff = np.max(np.abs(fp32_out - int8_out))

print("\n=== ECE 1D-CNN: PYTORCH TO ONNX EDGE BENCHMARK ===")
print(f"PyTorch (FP32)   | Latency: {pt_ms:.3f} ms/frame")
print(f"ONNX    (FP32)   | Size: {fp32_kb:.2f} KB | Latency: {onnx_fp32_ms:.3f} ms/frame ({pt_ms/onnx_fp32_ms:.2f}x faster)")
print(f"ONNX    (INT8)   | Size: {int8_kb:.2f} KB | Latency: {onnx_int8_ms:.3f} ms/frame ({pt_ms/onnx_int8_ms:.2f}x faster)")
print(f"Max Quantization Output Drift (FP32 vs INT8): {max_diff:.6f}")
