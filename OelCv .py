# ============================================================
# Handwritten Character & Digit Classifier - Full Pipeline
# Dataset: A-Z Handwritten Alphabets (CSV format)
# ============================================================
# INSTRUCTIONS:
#   1. Download dataset from Kaggle:
#      https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format
#   2. Place "A_Z Handwritten Data.csv" in the same folder
#   3. Run: python handwritten_classifier.py
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import os
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import Callback
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

np.random.seed(42)
tf.random.set_seed(42)

EPOCHS      = 2
IMG_SIZE    = 28
NUM_CLASSES = 26
BATCH_SIZE  = 128

# ============================================================
# SECTION 0 - Load Data
# ============================================================
print("\n" + "="*60)
print("SECTION 0: Loading Dataset")
print("="*60)

CSV_PATH = "A_Z Handwritten Data.csv"
if not os.path.exists(CSV_PATH):
    print("[ERROR] File not found: " + CSV_PATH)
    print("Download from Kaggle and place in same directory.")
    raise SystemExit(1)

df = pd.read_csv(CSV_PATH, header=None)
print("Dataset shape: " + str(df.shape))

labels = df.iloc[:, 0].values.astype(np.int32)
pixels = df.iloc[:, 1:].values.astype(np.float32) / 255.0

X = pixels.reshape(-1, IMG_SIZE, IMG_SIZE)
y = labels

print("Total samples: " + str(len(X)))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train: " + str(X_train.shape) + "  |  Test: " + str(X_test.shape))

lb = LabelBinarizer()
y_train_oh = lb.fit_transform(y_train)
y_test_oh  = lb.transform(y_test)

# ============================================================
# SECTION 1 - Manual Sobel & Laplacian (NumPy Only)
# ============================================================
print("\n" + "="*60)
print("SECTION 1: Manual Edge Detection (Sobel & Laplacian)")
print("="*60)

def manual_convolve2d(image, kernel):
    kh, kw = kernel.shape
    ih, iw = image.shape
    oh     = ih - kh + 1
    ow     = iw - kw + 1
    output = np.zeros((oh, ow), dtype=np.float64)
    for i in range(oh):
        for j in range(ow):
            output[i, j] = np.sum(image[i:i+kh, j:j+kw] * kernel)
    return output

def apply_sobel_manual(image):
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    Ky = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float64)
    Gx  = manual_convolve2d(image, Kx)
    Gy  = manual_convolve2d(image, Ky)
    mag = np.sqrt(Gx**2 + Gy**2)
    if mag.max() > 0:
        mag = (mag / mag.max() * 255).astype(np.uint8)
    return mag

def apply_laplacian_manual(image):
    K   = np.array([[ 0,  1,  0],
                    [ 1, -4,  1],
                    [ 0,  1,  0]], dtype=np.float64)
    lap = np.abs(manual_convolve2d(image, K))
    if lap.max() > 0:
        lap = (lap / lap.max() * 255).astype(np.uint8)
    return lap

def apply_sobel_cv2(img_u8):
    Gx  = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0, ksize=3)
    Gy  = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(Gx**2 + Gy**2)
    if mag.max() > 0:
        mag = (mag / mag.max() * 255).astype(np.uint8)
    return mag

def apply_laplacian_cv2(img_u8):
    lap = np.abs(cv2.Laplacian(img_u8, cv2.CV_64F))
    if lap.max() > 0:
        lap = (lap / lap.max() * 255).astype(np.uint8)
    return lap

sample_indices = [np.where(y_test == c)[0][0] for c in range(4)]
sample_imgs    = [(X_test[i] * 255).astype(np.uint8) for i in sample_indices]
sample_labels  = [chr(65 + y_test[i]) for i in sample_indices]

fig, axes = plt.subplots(4, 5, figsize=(14, 12))
fig.suptitle("Edge Detection: Manual NumPy vs OpenCV", fontsize=15, fontweight='bold')

col_titles = ["Original", "Sobel (Manual)", "Sobel (cv2)", "Laplacian (Manual)", "Laplacian (cv2)"]
for ax, title in zip(axes[0], col_titles):
    ax.set_title(title, fontsize=10, fontweight='bold')

for row, (img, label) in enumerate(zip(sample_imgs, sample_labels)):
    sm      = apply_sobel_manual(img.astype(np.float64))
    sc      = apply_sobel_cv2(img)
    lm      = apply_laplacian_manual(img.astype(np.float64))
    lc      = apply_laplacian_cv2(img)
    results = [img, sm, sc, lm, lc]
    cmaps   = ['gray', 'hot', 'hot', 'plasma', 'plasma']
    for col, (res, cmap) in enumerate(zip(results, cmaps)):
        axes[row, col].imshow(res, cmap=cmap)
        axes[row, col].axis('off')
    axes[row, 0].set_ylabel("Char: " + label, fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig("01_edge_detection_comparison.png", dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: 01_edge_detection_comparison.png")

for img, label in zip(sample_imgs[:2], sample_labels[:2]):
    sm   = apply_sobel_manual(img.astype(np.float64)).astype(np.float64)
    sc   = apply_sobel_cv2(img).astype(np.float64)
    diff = np.abs(sm - sc)
    print("  Char '" + label + "' Sobel MAE (manual vs cv2): " + str(round(diff.mean(), 4)))

# ============================================================
# SECTION 2 - Fully-Connected Neural Networks
# ============================================================
print("\n" + "="*60)
print("SECTION 2: Fully-Connected Neural Networks")
print("="*60)

X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat  = X_test.reshape(len(X_test),  -1)

# ── 2a. Simple FCNN ─────────────────────────────────────────
print("\n  [2a] Simple FCNN - 1 hidden layer (784->256->26)")

simple_nn = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(256, activation='relu', name='hidden1'),
    layers.Dense(NUM_CLASSES, activation='softmax', name='output')
], name="Simple_FCNN")

simple_nn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
simple_nn.summary()

hist_simple = simple_nn.fit(
    X_train_flat, y_train_oh,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test_flat, y_test_oh),
    verbose=1
)

simple_loss, simple_acc = simple_nn.evaluate(X_test_flat, y_test_oh, verbose=0)
print("  Simple FCNN  Test Acc: " + str(round(simple_acc * 100, 2)) + "%" +
      "   Loss: " + str(round(simple_loss, 4)))

# ── 2b. Deep FCNN ───────────────────────────────────────────
print("\n  [2b] Deep FCNN - 2 hidden layers (784->512->256->26)")

deep_nn = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(512, activation='relu', name='hidden1'),
    layers.Dense(256, activation='relu', name='hidden2'),
    layers.Dense(NUM_CLASSES, activation='softmax', name='output')
], name="Deep_FCNN")

deep_nn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
deep_nn.summary()

hist_deep = deep_nn.fit(
    X_train_flat, y_train_oh,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test_flat, y_test_oh),
    verbose=1
)

deep_loss, deep_acc = deep_nn.evaluate(X_test_flat, y_test_oh, verbose=0)
print("  Deep FCNN    Test Acc: " + str(round(deep_acc * 100, 2)) + "%" +
      "   Loss: " + str(round(deep_loss, 4)))

# ── FCNN Plot ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("FCNN Comparison: Simple vs Deep", fontsize=13, fontweight='bold')

ep = list(range(1, EPOCHS + 1))

color_list = [('steelblue',  "Simple FCNN (1 hidden)"),
              ('darkorange', "Deep FCNN (2 hidden)")]

for ax, hist, (color, name) in zip(axes, [hist_simple, hist_deep], color_list):
    ax.plot(ep, hist.history['accuracy'],
            color=color, lw=2, label='Train Acc')
    ax.plot(ep, hist.history['val_accuracy'],
            color=color, lw=2, ls='--', label='Val Acc')
    ax.plot(ep, hist.history['loss'],
            color='green', lw=2, label='Train Loss')
    ax.plot(ep, hist.history['val_loss'],
            color='green', lw=2, ls='--', label='Val Loss')
    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_xticks(ep)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("02_fcnn_comparison.png", dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: 02_fcnn_comparison.png")

# ============================================================
# SECTION 3 - CNN from Scratch
# ============================================================
print("\n" + "="*60)
print("SECTION 3: CNN from Scratch")
print("="*60)

X_train_4d = X_train[..., np.newaxis]
X_test_4d  = X_test[..., np.newaxis]

def build_scratch_cnn():
    inp = layers.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, 3, padding='same', name='conv1')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(64, 3, padding='same', name='conv2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inp, out, name="Scratch_CNN")

cnn = build_scratch_cnn()
cnn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
cnn.summary()

hist_cnn = cnn.fit(
    X_train_4d, y_train_oh,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test_4d, y_test_oh),
    verbose=1
)

cnn_loss, cnn_acc = cnn.evaluate(X_test_4d, y_test_oh, verbose=0)
print("  Scratch CNN  Test Acc: " + str(round(cnn_acc * 100, 2)) + "%" +
      "   Loss: " + str(round(cnn_loss, 4)))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("CNN from Scratch - Training Curves (Overfitting Analysis)",
             fontsize=12, fontweight='bold')
ep = list(range(1, EPOCHS + 1))

ax1.plot(ep, hist_cnn.history['accuracy'],     'b-o', label='Train Acc')
ax1.plot(ep, hist_cnn.history['val_accuracy'], 'r--o', label='Val Acc')
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.set_xticks(ep)
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(ep, hist_cnn.history['loss'],     'b-o', label='Train Loss')
ax2.plot(ep, hist_cnn.history['val_loss'], 'r--o', label='Val Loss')
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.set_xticks(ep)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("03_cnn_scratch_curves.png", dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: 03_cnn_scratch_curves.png")

# ============================================================
# SECTION 4 - Transfer Learning: MobileNetV2
# ============================================================
print("\n" + "="*60)
print("SECTION 4: Transfer Learning - MobileNetV2")
print("="*60)

MOBILE_SIZE = 96

def resize_batch(imgs, size):
    out = []
    for img in imgs:
        r = cv2.resize(img, (size, size))
        out.append(np.stack([r, r, r], axis=-1))
    return np.array(out, dtype=np.float32)

print("  Resizing images 28->96 ...")
X_train_mob = resize_batch(X_train, MOBILE_SIZE)
X_test_mob  = resize_batch(X_test,  MOBILE_SIZE)
X_train_mob = tf.keras.applications.mobilenet_v2.preprocess_input(X_train_mob * 255)
X_test_mob  = tf.keras.applications.mobilenet_v2.preprocess_input(X_test_mob  * 255)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(MOBILE_SIZE, MOBILE_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

inp_m  = layers.Input(shape=(MOBILE_SIZE, MOBILE_SIZE, 3))
xm     = base_model(inp_m, training=False)
xm     = layers.GlobalAveragePooling2D()(xm)
xm     = layers.Dense(256, activation='relu')(xm)
xm     = layers.Dropout(0.3)(xm)
out_m  = layers.Dense(NUM_CLASSES, activation='softmax')(xm)
mobile_model = Model(inp_m, out_m, name="MobileNetV2_Transfer")

lr_log = []

class LRLogger(Callback):
    def __init__(self, phase):
        super().__init__()
        self.phase = phase
    def on_epoch_end(self, epoch, logs=None):
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        lr_log.append((self.phase, epoch + 1, lr))

print("  Phase 1: Frozen base (LR=1e-3) ...")
mobile_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
hist_mob1 = mobile_model.fit(
    X_train_mob, y_train_oh,
    epochs=EPOCHS,
    batch_size=64,
    validation_data=(X_test_mob, y_test_oh),
    callbacks=[LRLogger('frozen')],
    verbose=1
)

print("  Phase 2: Fine-tune top 10 layers (LR=1e-5) ...")
base_model.trainable = True
for layer in base_model.layers[:-10]:
    layer.trainable = False

mobile_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
hist_mob2 = mobile_model.fit(
    X_train_mob, y_train_oh,
    epochs=EPOCHS,
    batch_size=64,
    validation_data=(X_test_mob, y_test_oh),
    callbacks=[LRLogger('finetune')],
    verbose=1
)

mob_loss, mob_acc = mobile_model.evaluate(X_test_mob, y_test_oh, verbose=0)
print("  MobileNetV2  Test Acc: " + str(round(mob_acc * 100, 2)) + "%" +
      "   Loss: " + str(round(mob_loss, 4)))

frozen_lrs   = [(e, lr) for phase, e, lr in lr_log if phase == 'frozen']
finetune_lrs = [(e, lr) for phase, e, lr in lr_log if phase == 'finetune']

plt.figure(figsize=(8, 4))
if frozen_lrs:
    fe, fl = zip(*frozen_lrs)
    plt.plot(list(fe), list(fl), 'b-o', label='Phase 1: Frozen base (LR=1e-3)')
if finetune_lrs:
    te, tl = zip(*finetune_lrs)
    plt.plot(list(te), list(tl), 'r-o', label='Phase 2: Fine-tune top 10 (LR=1e-5)')
plt.yscale('log')
plt.title("MobileNetV2 - Learning Rate vs Epoch")
plt.xlabel("Epoch within Phase")
plt.ylabel("Learning Rate (log scale)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("04_mobilenetv2_lr_curve.png", dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: 04_mobilenetv2_lr_curve.png")

# ============================================================
# SECTION 5 - Mini-VGG + Feature Maps
# ============================================================
print("\n" + "="*60)
print("SECTION 5: Mini-VGG Architecture")
print("="*60)

def build_mini_vgg():
    inp = layers.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, 3, padding='same', activation='relu', name='vgg_conv1_1')(inp)
    x = layers.Conv2D(32, 3, padding='same', activation='relu', name='vgg_conv1_2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu', name='vgg_conv2_1')(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu', name='vgg_conv2_2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inp, out, name="Mini_VGG")

vgg = build_mini_vgg()
vgg.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
vgg.summary()

hist_vgg = vgg.fit(
    X_train_4d, y_train_oh,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test_4d, y_test_oh),
    verbose=1
)

vgg_loss, vgg_acc = vgg.evaluate(X_test_4d, y_test_oh, verbose=0)
print("  Mini-VGG     Test Acc: " + str(round(vgg_acc * 100, 2)) + "%" +
      "   Loss: " + str(round(vgg_loss, 4)))

print("  Visualizing intermediate feature maps ...")
conv_names = ['vgg_conv1_1', 'vgg_conv1_2', 'vgg_conv2_1', 'vgg_conv2_2']
feat_model = Model(
    inputs=vgg.input,
    outputs=[vgg.get_layer(n).output for n in conv_names]
)
sample_img = X_test_4d[0:1]
feat_maps  = feat_model.predict(sample_img, verbose=0)

fig, axes = plt.subplots(4, 8, figsize=(18, 9))
fig.suptitle("Mini-VGG Feature Maps - Char: " + chr(65 + int(y_test[0])),
             fontsize=13, fontweight='bold')
for row, (fmap, lname) in enumerate(zip(feat_maps, conv_names)):
    for col in range(8):
        ax = axes[row, col]
        if col < fmap.shape[-1]:
            ax.imshow(fmap[0, :, :, col], cmap='viridis')
        ax.axis('off')
    axes[row, 0].set_ylabel(lname, fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig("05_feature_maps_vgg.png", dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: 05_feature_maps_vgg.png")

# ============================================================
# SECTION 6 - Model Comparison Bar Charts
# ============================================================
print("\n" + "="*60)
print("SECTION 6: Model Comparison")
print("="*60)

models_info = [
    ("Simple FCNN", simple_acc, simple_loss, simple_nn),
    ("Deep FCNN",   deep_acc,   deep_loss,   deep_nn),
    ("Scratch CNN", cnn_acc,    cnn_loss,    cnn),
    ("MobileNetV2", mob_acc,    mob_loss,    mobile_model),
    ("Mini-VGG",    vgg_acc,    vgg_loss,    vgg),
]

names  = [m[0] for m in models_info]
accs   = [m[1] * 100 for m in models_info]
losses = [m[2] for m in models_info]
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Model Comparison - All Architectures", fontsize=13, fontweight='bold')

bars1 = ax1.bar(names, accs, color=colors, edgecolor='black', linewidth=0.8)
ax1.set_title("Test Accuracy (%)")
ax1.set_ylabel("%")
ax1.set_ylim(0, 110)
ax1.set_xticklabels(names, rotation=15, ha='right')
for bar, val in zip(bars1, accs):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        str(round(val, 1)) + "%",
        ha='center', va='bottom', fontsize=9, fontweight='bold'
    )

bars2 = ax2.bar(names, losses, color=colors, edgecolor='black', linewidth=0.8)
ax2.set_title("Test Loss")
ax2.set_ylabel("Loss")
ax2.set_xticklabels(names, rotation=15, ha='right')
for bar, val in zip(bars2, losses):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.002,
        str(round(val, 3)),
        ha='center', va='bottom', fontsize=9, fontweight='bold'
    )

ax1.grid(axis='y', alpha=0.3)
ax2.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("06_model_comparison.png", dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: 06_model_comparison.png")

# ============================================================
# SECTION 7 - Weight & Bias Statistics
# ============================================================
print("\n" + "="*60)
print("SECTION 7: Weight & Bias Statistics (Output Layer)")
print("="*60)

header = "  {:<18} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}".format(
    "Model", "W_mean", "W_std", "W_min", "W_max", "B_mean", "B_std"
)
print("\n" + header)
print("  " + "-"*76)

for name, acc, loss, model in models_info:
    dense_layers = [l for l in model.layers if isinstance(l, layers.Dense)]
    if not dense_layers:
        continue
    W, b = dense_layers[-1].get_weights()
    row = "  {:<18} {:>10.5f} {:>10.5f} {:>10.5f} {:>10.5f} {:>10.5f} {:>10.5f}".format(
        name,
        float(W.mean()),
        float(W.std()),
        float(W.min()),
        float(W.max()),
        float(b.mean()),
        float(b.std())
    )
    print(row)

# ── Weight distribution plots ────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Weight Distributions - Output Dense Layer", fontsize=13, fontweight='bold')
axes_flat = axes.flatten()

for idx, (name, acc, loss, model) in enumerate(models_info):
    dense_layers = [l for l in model.layers if isinstance(l, layers.Dense)]
    if not dense_layers:
        continue
    W, b = dense_layers[-1].get_weights()
    w_mean = round(float(W.mean()), 4)
    w_std  = round(float(W.std()),  4)
    b_mean = round(float(b.mean()), 4)
    b_std  = round(float(b.std()),  4)

    ax = axes_flat[idx]
    ax.hist(W.flatten(), bins=60, color=colors[idx], alpha=0.75, edgecolor='none')
    ax.axvline(W.mean(), color='red',   linestyle='--', lw=1.5,
               label="mean=" + str(w_mean))
    ax.axvline(W.std(),  color='green', linestyle='--', lw=1.5,
               label="std=" + str(w_std))
    ax.set_title(name + "\nBias  mean=" + str(b_mean) + "  std=" + str(b_std),
                 fontsize=9)
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

axes_flat[-1].axis('off')
plt.tight_layout()
plt.savefig("07_weight_distributions.png", dpi=120, bbox_inches='tight')
plt.close()
print("  Saved: 07_weight_distributions.png")

# ============================================================
# FINAL SUMMARY TABLE
# ============================================================
print("\n" + "="*60)
print("FINAL SUMMARY TABLE")
print("="*60)

print("\n  " + "{:<20} {:>15} {:>12} {:>12}".format(
    "Model", "Test Accuracy", "Test Loss", "Params"))
print("  " + "-"*62)

for name, acc, loss, model in models_info:
    params = model.count_params()
    print("  " + "{:<20} {:>14.2f}%  {:>12.4f}  {:>12,}".format(
        name, acc * 100, loss, params))

print("\n  Plots saved:")
saved_plots = [
    "01_edge_detection_comparison.png  - Sobel & Laplacian: Manual vs cv2",
    "02_fcnn_comparison.png            - Simple vs Deep FCNN curves",
    "03_cnn_scratch_curves.png         - Scratch CNN accuracy & loss",
    "04_mobilenetv2_lr_curve.png       - LR vs Epoch (MobileNetV2)",
    "05_feature_maps_vgg.png           - Mini-VGG intermediate feature maps",
    "06_model_comparison.png           - All models accuracy & loss bars",
    "07_weight_distributions.png       - Weight & bias distributions",
]
for s in saved_plots:
    print("    OK " + s)

print("\nPipeline complete!")
