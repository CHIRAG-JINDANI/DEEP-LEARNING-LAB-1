# MNIST Inference Benchmark — Python side

Run these in order. Each one writes files the next one depends on.

## 1. `train.py`
- Downloads real MNIST (via a GitHub-hosted pickle mirror) if not already present at `mnist.pkl.gz` in the same folder — grab it yourself first if needed:
  `curl -L -o mnist.pkl.gz "https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz"`
- Trains a small CNN (Conv16→Conv32→FC128→FC10) on 20k MNIST samples, 3 epochs, CPU only (~20s).
- Picks 10 test images, one per digit 0–9.
- Saves: `model.pt` (state_dict), `model_full.pt` (whole model), `model.onnx` (ONNX export), `sample_X.npy` / `sample_y.npy` (the 10 chosen images + labels).

## 2. `build_tf.py`
- Loads `model.pt`'s weights and manually transfers them into an architecturally-identical Keras/TensorFlow model (not an auto-converter — direct weight copy, so it's numerically the same model).
- Verifies TF's predictions on the 10 sample images match PyTorch's exactly.
- Saves: `model.keras`, `tf_savedmodel/`.

## 3. `benchmark.py`
- Loads all three model formats (PyTorch, ONNX Runtime, TensorFlow).
- Times single-image (10 images, looped individually) and batch (all 10 at once) inference, 50 runs each + 5 warmup.
- Saves: `results.json` (mean/median/std/min/max/raw per framework per mode).

## 4. `build_report.py`
- Reads `results.json` + a base64-embedded grid image of the 10 samples.
- Generates a fully self-contained HTML report (`mnist_inference_benchmark.html`) with hand-drawn inline SVG bar charts — no CDN/internet dependency, so it renders offline.
- **Note:** this script expects `grid_b64.txt` (base64 of the 10-digit grid PNG) in the same folder. If you don't have it, regenerate the grid image and its base64 like this:

```python
import numpy as np, matplotlib.pyplot as plt, base64

X = np.load('sample_X.npy')
y = np.load('sample_y.npy')

fig, axes = plt.subplots(2, 5, figsize=(12, 5.2), dpi=130)
fig.patch.set_facecolor('#0a0e17')
for i, ax in enumerate(axes.flat):
    ax.imshow(X[i].reshape(28, 28), cmap='gray')
    ax.set_title(f"label: {y[i]}", color='#e7ebf3', fontsize=13, fontfamily='monospace', pad=8)
    ax.axis('off')
fig.tight_layout()
fig.savefig('sample_images/all_10_samples_grid.png', bbox_inches='tight', facecolor='#0a0e17', dpi=130)

with open('sample_images/all_10_samples_grid.png', 'rb') as f:
    b64 = base64.b64encode(f.read()).decode()
with open('grid_b64.txt', 'w') as f:
    f.write(b64)
```

## Requirements

```
pip install "torch==2.2.2" "numpy<2" onnx onnxruntime tensorflow-cpu matplotlib
```

(Careful with plain `pip install torch` on Linux — recent versions pull in
several GB of separate NVIDIA CUDA wheels as dependencies even for CPU-only
use. Pinning `torch==2.2.2` gets you an older self-contained CPU-capable
wheel without that bloat. If you're on Mac/Windows this generally isn't an
issue.)

## Full run

```bash
python train.py
python build_tf.py
python benchmark.py
python build_report.py
```
