import gzip, pickle, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(42)
torch.manual_seed(42)

# ---- Load real MNIST ----
with gzip.open('/home/claude/mnist_bench/mnist.pkl.gz', 'rb') as f:
    train_set, valid_set, test_set = pickle.load(f, encoding='latin1')

X_train, y_train = train_set
X_valid, y_valid = valid_set
X_test, y_test = test_set

print("train:", X_train.shape, "valid:", X_valid.shape, "test:", X_test.shape)

# ---- CNN architecture ----
class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 28->14
        x = self.pool(F.relu(self.conv2(x)))   # 14->7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

device = torch.device('cpu')
model = MnistCNN().to(device)

# ---- Prepare tensors ----
def to_tensor(X, y, n=None):
    if n:
        X, y = X[:n], y[:n]
    X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 28, 28)
    y = torch.tensor(y, dtype=torch.long)
    return X, y

# use a subset for fast training - plenty for a clean demo model
Xtr, ytr = to_tensor(X_train, y_train, n=20000)
Xva, yva = to_tensor(X_valid, y_valid, n=2000)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

batch_size = 128
n_epochs = 3
n = Xtr.size(0)

t0 = time.time()
for epoch in range(n_epochs):
    model.train()
    perm = torch.randperm(n)
    total_loss = 0
    for i in range(0, n, batch_size):
        idx = perm[i:i+batch_size]
        xb, yb = Xtr[idx], ytr[idx]
        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item() * xb.size(0)

    model.eval()
    with torch.no_grad():
        val_out = model(Xva)
        val_acc = (val_out.argmax(1) == yva).float().mean().item()
    print(f"epoch {epoch+1}/{n_epochs}  loss={total_loss/n:.4f}  val_acc={val_acc:.4f}")

print(f"training time: {time.time()-t0:.1f}s")

# ---- Test accuracy ----
Xte, yte = to_tensor(X_test, y_test)
model.eval()
with torch.no_grad():
    test_out = model(Xte)
    test_acc = (test_out.argmax(1) == yte).float().mean().item()
print(f"test_acc={test_acc:.4f}")

# ---- Save PyTorch model ----
torch.save(model.state_dict(), '/home/claude/mnist_bench/model.pt')
torch.save(model, '/home/claude/mnist_bench/model_full.pt')

# ---- Pick 10 fixed test images (one per digit where possible) ----
chosen_idx = []
seen_digits = set()
for i in range(len(y_test)):
    d = int(y_test[i])
    if d not in seen_digits:
        seen_digits.add(d)
        chosen_idx.append(i)
    if len(seen_digits) == 10:
        break
print("chosen indices:", chosen_idx, "labels:", [int(y_test[i]) for i in chosen_idx])

sample_X = X_test[chosen_idx].astype(np.float32)  # (10, 784)
sample_y = np.array([y_test[i] for i in chosen_idx], dtype=np.int64)
np.save('/home/claude/mnist_bench/sample_X.npy', sample_X)
np.save('/home/claude/mnist_bench/sample_y.npy', sample_y)

# sanity check predictions on the 10 chosen images
with torch.no_grad():
    xb = torch.tensor(sample_X).view(-1, 1, 28, 28)
    preds = model(xb).argmax(1).numpy()
print("sample preds:", preds)
print("sample true :", sample_y)

# ---- Export to ONNX ----
dummy = torch.randn(1, 1, 28, 28)
torch.onnx.export(
    model, dummy, '/home/claude/mnist_bench/model.onnx',
    input_names=['input'], output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
    opset_version=13
)
print("Exported ONNX model.")
