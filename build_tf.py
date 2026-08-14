import numpy as np
import torch
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Load the trained pytorch state dict
sd = torch.load('/home/claude/mnist_bench/model.pt', map_location='cpu')

# Build identical-architecture Keras model
inputs = keras.Input(shape=(28, 28, 1), name='input')
x = layers.Conv2D(16, 3, padding='same', activation='relu', name='conv1')(inputs)
x = layers.MaxPooling2D(2, name='pool1')(x)
x = layers.Conv2D(32, 3, padding='same', activation='relu', name='conv2')(x)
x = layers.MaxPooling2D(2, name='pool2')(x)
x = layers.Permute((3, 1, 2), name='to_chw')(x)   # match PyTorch's flatten order (C,H,W)
x = layers.Flatten(name='flatten')(x)
x = layers.Dense(128, activation='relu', name='fc1')(x)
outputs = layers.Dense(10, name='fc2')(x)
tf_model = keras.Model(inputs, outputs)

# ---- Transfer weights ----
# Conv2D: torch (out,in,kh,kw) -> tf (kh,kw,in,out)
def conv_w(t):
    return t.detach().numpy().transpose(2, 3, 1, 0)

def dense_w(t):
    return t.detach().numpy().transpose(1, 0)

tf_model.get_layer('conv1').set_weights([conv_w(sd['conv1.weight']), sd['conv1.bias'].numpy()])
tf_model.get_layer('conv2').set_weights([conv_w(sd['conv2.weight']), sd['conv2.bias'].numpy()])
tf_model.get_layer('fc1').set_weights([dense_w(sd['fc1.weight']), sd['fc1.bias'].numpy()])
tf_model.get_layer('fc2').set_weights([dense_w(sd['fc2.weight']), sd['fc2.bias'].numpy()])

# ---- Verify against the 10 sample images ----
sample_X = np.load('/home/claude/mnist_bench/sample_X.npy')  # (10, 784)
sample_y = np.load('/home/claude/mnist_bench/sample_y.npy')

tf_input = sample_X.reshape(-1, 28, 28, 1)
tf_preds = tf_model.predict(tf_input, verbose=0).argmax(1)
print("TF preds :", tf_preds)
print("True     :", sample_y)
assert (tf_preds == sample_y).all(), "TF weight transfer mismatch!"
print("TF model matches PyTorch predictions on all 10 samples.")

# Save as Keras format + SavedModel
tf_model.save('/home/claude/mnist_bench/model.keras')
tf_model.export('/home/claude/mnist_bench/tf_savedmodel')
print("Saved TF model.")
