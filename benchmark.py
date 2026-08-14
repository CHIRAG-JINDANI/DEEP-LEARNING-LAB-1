import time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
import tensorflow as tf

N_RUNS = 50
N_WARMUP = 5

sample_X = np.load('/home/claude/mnist_bench/sample_X.npy').astype(np.float32)  # (10, 784)
sample_y = np.load('/home/claude/mnist_bench/sample_y.npy')

# ---------- Model definition (must match train.py) ----------
class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ---------- Load models ----------
torch_model = MnistCNN()
torch_model.load_state_dict(torch.load('/home/claude/mnist_bench/model.pt', map_location='cpu'))
torch_model.eval()

ort_session = ort.InferenceSession('/home/claude/mnist_bench/model.onnx',
                                    providers=['CPUExecutionProvider'])
ort_input_name = ort_session.get_inputs()[0].name

tf_model = tf.keras.models.load_model('/home/claude/mnist_bench/model.keras')
tf_infer = tf.function(lambda x: tf_model(x, training=False))

# ---------- Input prep per framework ----------
torch_single = [torch.tensor(sample_X[i]).view(1, 1, 28, 28) for i in range(10)]
torch_batch = torch.tensor(sample_X).view(10, 1, 28, 28)

ort_single = [sample_X[i].reshape(1, 1, 28, 28) for i in range(10)]
ort_batch = sample_X.reshape(10, 1, 28, 28)

tf_single = [tf.constant(sample_X[i].reshape(1, 28, 28, 1)) for i in range(10)]
tf_batch = tf.constant(sample_X.reshape(10, 28, 28, 1))


def time_fn(fn, n_runs=N_RUNS, n_warmup=N_WARMUP):
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
    return times


results = {"single_image": {}, "batch": {}}

# ================= SINGLE IMAGE (looped over 10 images individually) =================

# --- PyTorch single ---
def pt_single_all():
    with torch.no_grad():
        for x in torch_single:
            torch_model(x)

results["single_image"]["PyTorch"] = time_fn(pt_single_all)

# --- ONNX Runtime single ---
def ort_single_all():
    for x in ort_single:
        ort_session.run(None, {ort_input_name: x})

results["single_image"]["ONNX Runtime"] = time_fn(ort_single_all)

# --- TensorFlow single ---
def tf_single_all():
    for x in tf_single:
        tf_infer(x)

results["single_image"]["TensorFlow"] = time_fn(tf_single_all)

# ================= BATCH (all 10 images in one call) =================

def pt_batch():
    with torch.no_grad():
        torch_model(torch_batch)

results["batch"]["PyTorch"] = time_fn(pt_batch)

def ort_batch_fn():
    ort_session.run(None, {ort_input_name: ort_batch})

results["batch"]["ONNX Runtime"] = time_fn(ort_batch_fn)

def tf_batch_fn():
    tf_infer(tf_batch)

results["batch"]["TensorFlow"] = time_fn(tf_batch_fn)

# ================= Summarize =================
summary = {"single_image": {}, "batch": {}}
for section in results:
    for fw, times in results[section].items():
        arr = np.array(times)
        summary[section][fw] = {
            "mean_ms": float(arr.mean()),
            "std_ms": float(arr.std()),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "median_ms": float(np.median(arr)),
            "raw_ms": times,
        }

with open('/home/claude/mnist_bench/results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("=== SINGLE IMAGE (10 images, looped, per full pass) ===")
for fw, s in summary["single_image"].items():
    print(f"{fw:15s} mean={s['mean_ms']:.3f}ms  std={s['std_ms']:.3f}  min={s['min_ms']:.3f}  max={s['max_ms']:.3f}")

print("\n=== BATCH (all 10 images, single call) ===")
for fw, s in summary["batch"].items():
    print(f"{fw:15s} mean={s['mean_ms']:.3f}ms  std={s['std_ms']:.3f}  min={s['min_ms']:.3f}  max={s['max_ms']:.3f}")

print("\nSaved results.json")
