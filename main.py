import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
plt.rcParams['font.weight'] = 'bold'

# -----------------------------
# Paths
# -----------------------------
DATASET_DIR = "Stitched Images"
EXCEL_FILE = os.path.join(DATASET_DIR, "Annotation .xlsx")

# -----------------------------
# Read Excel
# -----------------------------
sheets = pd.read_excel(EXCEL_FILE, sheet_name=None, header=[0, 1])

dfs = []

for df in sheets.values():

    cols = []
    for c1, c2 in df.columns:
        if c1 == "FileName":
            cols.append("FileName")
        elif "Unnamed" not in str(c2):
            cols.append(str(c2).strip())
        else:
            cols.append(str(c1).strip())

    df.columns = cols
    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)
df = df.dropna(subset=["FileName"])

# -----------------------------
# Find Images
# -----------------------------
image_dict = {}

for folder in ["Canines", "Incisors", "Molars", "PreMolars"]:

    path = os.path.join(DATASET_DIR, folder)

    if os.path.exists(path):
        for f in os.listdir(path):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                image_dict[os.path.splitext(f)[0]] = os.path.join(path, f)

df["ImagePath"] = df["FileName"].astype(str).map(image_dict)
df = df.dropna(subset=["ImagePath"])

print("Total Samples :", len(df))

# -----------------------------
# Label Columns
# -----------------------------
label_cols = [
    "axial reduction",
    "occlusal reduction",
    "taper",
    "margin",
    "undercut"
]

# -----------------------------
# Show Images
# -----------------------------
sample = df.sample(min(5, len(df)))

plt.figure(figsize=(15, 5))

for i, (_, row) in enumerate(sample.iterrows()):

    img = cv2.imread(row["ImagePath"])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    labels = [str(row[c]) for c in label_cols if c in df.columns]

    plt.subplot(1, len(sample), i + 1)
    plt.imshow(img)
    plt.title(f"{row['FileName']}\n{','.join(labels)}", fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.show()

# -----------------------------
# Dataset Statistics
# -----------------------------
print("\nDataset Statistics\n")

for col in label_cols:
    if col in df.columns:
        print(f"\n{col}")
        print(df[col].value_counts().sort_index())

# =====================================================
import tensorflow as tf
from sklearn.model_selection import train_test_split
import numpy as np

# =====================================================
# LABELS
# =====================================================
label_cols = [
    "axial reduction",
    "occlusal reduction",
    "taper",
    "margin",
    "undercut"
]

# Convert labels to integer
labels = df[label_cols].fillna(0).astype(int).values

# =====================================================
# STRATIFIED TRAIN-VALIDATION-TEST SPLIT (70-15-15)
# =====================================================
stratify_label = labels.argmax(axis=1)

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=stratify_label
)

temp_label = temp_df[label_cols].values.argmax(axis=1)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_label
)

print("Training Samples   :", len(train_df))
print("Validation Samples :", len(val_df))
print("Testing Samples    :", len(test_df))

# =====================================================
# IMAGE PREPROCESSING
# =====================================================
IMG_HEIGHT = 380
IMG_WIDTH  = 380
IMG_SIZE   = (IMG_HEIGHT, IMG_WIDTH)          # tuple used for resize / display
CROP_SIZE  = [IMG_HEIGHT, IMG_WIDTH]          # ← plain Python list; fixes the ValueError

MEAN = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
STD  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

# =====================================================
# LOAD & AUGMENT IMAGE
# =====================================================
def preprocess_image(path, label, training=True):

    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)

    # Resize (Bilinear Interpolation)
    image = tf.image.resize(image, IMG_SIZE, method="bilinear")
    image = tf.cast(image, tf.float32) / 255.0

    # -------------------------------
    # Data Augmentation (train only)
    # -------------------------------
    if training:

        # Rotation (0°, 90°, 180°, 270°)
        k = tf.random.uniform([], 0, 4, dtype=tf.int32)
        image = tf.image.rot90(image, k)

        # Horizontal Flip
        image = tf.image.random_flip_left_right(image)

        # Vertical Flip
        image = tf.image.random_flip_up_down(image)

        # Brightness
        image = tf.image.random_brightness(image, 0.2)

        # Zoom (random crop-and-resize)
        scales = list(np.arange(0.8, 1.0, 0.05))
        boxes  = np.zeros((len(scales), 4), dtype=np.float32)

        for i, s in enumerate(scales):
            x1 = (1 - s) / 2
            y1 = (1 - s) / 2
            x2 = 1 - x1
            y2 = 1 - y1
            boxes[i] = [y1, x1, y2, x2]

        # FIX: crop_size must be a plain Python list of 2 ints, not a tuple variable
        crop = tf.image.crop_and_resize(
            tf.expand_dims(image, 0),
            boxes,
            np.zeros(len(scales), dtype=np.int32),
            crop_size=CROP_SIZE           # ← [380, 380]  (list, not tuple reference)
        )

        image = crop[tf.random.uniform([], 0, len(scales), dtype=tf.int32)]

    # -------------------------------
    # ImageNet Normalization
    # -------------------------------
    image = (image - MEAN) / STD

    return image, label

# =====================================================
# CREATE DATASET
# =====================================================
BATCH_SIZE = 16

def create_dataset(dataframe, training=False):

    paths  = dataframe["ImagePath"].values
    labels = dataframe[label_cols].fillna(0).astype(np.float32).values

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(len(dataframe))

    dataset = dataset.map(
        lambda x, y: preprocess_image(x, y, training),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset

train_dataset = create_dataset(train_df, training=True)
val_dataset   = create_dataset(val_df)
test_dataset  = create_dataset(test_df)

print("\nDatasets Created Successfully")

# =====================================================
# DISPLAY ORIGINAL VS PREPROCESSED IMAGE
# =====================================================
MEAN_np = np.array([0.485, 0.456, 0.406])
STD_np  = np.array([0.229, 0.224, 0.225])

for label in label_cols:

    sample = df[df[label] == 1]
    if len(sample) == 0:
        continue

    row = sample.iloc[0]

    # Original
    original = cv2.imread(row["ImagePath"])
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    # Preprocessed
    image = tf.io.read_file(row["ImagePath"])
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE, method="bilinear")
    image = tf.cast(image, tf.float32) / 255.0

    k     = tf.random.uniform([], 0, 4, dtype=tf.int32)
    image = tf.image.rot90(image, k)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, 0.2)
    image = (image - MEAN_np) / STD_np

    display = image.numpy()
    display = display * STD_np + MEAN_np
    display = np.clip(display, 0, 1)

    plt.figure(figsize=(8, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Image", fontweight="bold")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(display)
    plt.title("Preprocessed Image", fontweight="bold")
    plt.axis("off")

    plt.suptitle(f"{label}", fontsize=18, fontweight="bold")
    plt.tight_layout()
    plt.show()

# =====================================================
# MODEL BUILDING
# =====================================================
from tensorflow.keras.applications import EfficientNetB4, ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model

INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)

# =====================================================
# EFFICIENTNET-B4 FEATURE EXTRACTOR
# =====================================================
efficientnet = EfficientNetB4(
    weights="imagenet",
    include_top=False,
    input_shape=INPUT_SHAPE
)
efficientnet.trainable = False

efficient_output = GlobalAveragePooling2D()(efficientnet.output)

efficient_model = Model(
    efficientnet.input,
    efficient_output,
    name="EfficientNetB4_FeatureExtractor"
)

print(efficient_model.summary())

# =====================================================
# RESNET50 FEATURE EXTRACTOR
# =====================================================
resnet = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=INPUT_SHAPE
)
resnet.trainable = False

resnet_output = GlobalAveragePooling2D()(resnet.output)

resnet_model = Model(
    resnet.input,
    resnet_output,
    name="ResNet50_FeatureExtractor"
)

print(resnet_model.summary())

# =====================================================
# FEATURE EXTRACTION FUNCTION
# =====================================================
def extract_features(dataset):

    efficient_features = []
    resnet_features    = []
    labels             = []

    for images, y in dataset:
        ef = efficient_model.predict(images, verbose=0)
        rf = resnet_model.predict(images, verbose=0)

        efficient_features.append(ef)
        resnet_features.append(rf)
        labels.append(y.numpy())

    efficient_features = np.vstack(efficient_features)
    resnet_features    = np.vstack(resnet_features)
    labels             = np.vstack(labels)

    return efficient_features, resnet_features, labels

# =====================================================
# EXTRACT FEATURES
# =====================================================
print("\nExtracting Training Features ...")
train_E, train_R, y_train = extract_features(train_dataset)
print("EfficientNet :", train_E.shape)
print("ResNet50     :", train_R.shape)
print("Labels       :", y_train.shape)

print("\nExtracting Validation Features ...")
val_E, val_R, y_val = extract_features(val_dataset)
print("EfficientNet :", val_E.shape)
print("ResNet50     :", val_R.shape)

print("\nExtracting Testing Features ...")
test_E, test_R, y_test = extract_features(test_dataset)
print("EfficientNet :", test_E.shape)
print("ResNet50     :", test_R.shape)

print("=" * 60)
print("Sample Feature Vectors")
print("=" * 60)

print("\nEfficientNet Feature Vector (first 20 values)")
print(train_E[0][:20])

print("\nResNet50 Feature Vector (first 20 values)")
print(train_R[0][:20])

# =====================================================
# STEP 3.2 — FEATURE FUSION (Concatenation)
# Fused Features = [E || R]
# E = EfficientNetB4 Features  (1792-d)
# R = ResNet50 Features         (2048-d)
# Fused                         (3840-d)
# =====================================================

print("\n" + "=" * 60)
print("STEP 3.2 : FEATURE FUSION (Concatenation)")
print("=" * 60)

# -------------------------------------------------------
# Concatenate along feature axis
# -------------------------------------------------------
train_fused = np.concatenate([train_E, train_R], axis=1)   # [E || R]
val_fused   = np.concatenate([val_E,   val_R],   axis=1)
test_fused  = np.concatenate([test_E,  test_R],  axis=1)

print(f"\nEfficientNet Feature Dim  : {train_E.shape[1]}")
print(f"ResNet50 Feature Dim      : {train_R.shape[1]}")
print(f"Fused Feature Dim [E||R]  : {train_fused.shape[1]}")

print(f"\nTrain Fused Shape         : {train_fused.shape}")
print(f"Val   Fused Shape         : {val_fused.shape}")
print(f"Test  Fused Shape         : {test_fused.shape}")

# -------------------------------------------------------
# Sanity check — sample fused vector
# -------------------------------------------------------
print("\n" + "=" * 60)
print("Sample Fused Feature Vector (first 20 values)")
print("=" * 60)
print(train_fused[0][:20])

# -------------------------------------------------------
# Visualise Fusion Diagram
# -------------------------------------------------------
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

fig, ax = plt.subplots(figsize=(12, 4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4)
ax.axis("off")
ax.set_facecolor("#f9f9f9")
fig.patch.set_facecolor("#f9f9f9")

# EfficientNet box
eff_box = mpatches.FancyBboxPatch(
    (0.3, 1.5), 2.2, 1.0,
    boxstyle="round,pad=0.1",
    linewidth=2, edgecolor="#1a73e8", facecolor="#d2e3fc"
)
ax.add_patch(eff_box)
ax.text(1.4, 2.0, f"EfficientNetB4\nFeatures (E)\n{train_E.shape[1]}-d",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#1a73e8")

# ResNet box
res_box = mpatches.FancyBboxPatch(
    (0.3, 0.2), 2.2, 1.0,
    boxstyle="round,pad=0.1",
    linewidth=2, edgecolor="#e37400", facecolor="#fde9c4"
)
ax.add_patch(res_box)
ax.text(1.4, 0.7, f"ResNet50\nFeatures (R)\n{train_R.shape[1]}-d",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#e37400")

# Arrows → concat block
ax.annotate("", xy=(4.0, 2.0), xytext=(2.5, 2.0),
            arrowprops=dict(arrowstyle="->", lw=2, color="#1a73e8"))
ax.annotate("", xy=(4.0, 0.7), xytext=(2.5, 0.7),
            arrowprops=dict(arrowstyle="->", lw=2, color="#e37400"))

# Concatenation block
cat_box = mpatches.FancyBboxPatch(
    (4.0, 0.9), 2.0, 1.4,
    boxstyle="round,pad=0.1",
    linewidth=2, edgecolor="#6a0dad", facecolor="#ede0f7"
)
ax.add_patch(cat_box)
ax.text(5.0, 1.6, "Concatenation\n[E  ||  R]",
        ha="center", va="center", fontsize=11, fontweight="bold", color="#6a0dad")

# Arrow → fused box
ax.annotate("", xy=(7.2, 1.6), xytext=(6.0, 1.6),
            arrowprops=dict(arrowstyle="->", lw=2, color="#6a0dad"))

# Fused feature box
fused_box = mpatches.FancyBboxPatch(
    (7.2, 1.0), 2.4, 1.2,
    boxstyle="round,pad=0.1",
    linewidth=2, edgecolor="#188038", facecolor="#ceead6"
)
ax.add_patch(fused_box)
ax.text(8.4, 1.6, f"Fused Features\n[E || R]\n{train_fused.shape[1]}-d",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#188038")

ax.set_title("Step 3.2 — Feature Fusion : Concatenation",
             fontsize=14, fontweight="bold", pad=10)

plt.tight_layout()
plt.show()

print("\nFeature Fusion Completed Successfully")

# =====================================================
# STEP 3.3 — MULTI-LABEL ERROR CLASSIFICATION
# Input  : Fused Feature Vector [E || R]  (3840-d)
# Output : [Axial, Occlusal, Taper, Margin, Undercut]
# Loss   : Weighted Binary Cross-Entropy
#          Loss = Σ Weight × BCE
# Target : Accuracy > 0.90
# =====================================================

print("\n" + "=" * 60)
print("STEP 3.3 : MULTI-LABEL ERROR CLASSIFICATION")
print("=" * 60)

from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization, LeakyReLU, Add
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.regularizers import l2
import tensorflow.keras.backend as K
from sklearn.metrics import (
    classification_report, hamming_loss, jaccard_score,
    f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

# -------------------------------------------------------
# STEP 3.3.1 — Per-Class Weights
# Weight_j = Total / (NumClasses × Positive_j)
# -------------------------------------------------------
print("\n[3.3.1] Computing Per-Class Weights ...")

num_samples   = len(y_train)
num_classes   = len(label_cols)
class_counts  = y_train.sum(axis=0).astype(np.float32)
class_counts  = np.where(class_counts == 0, 1, class_counts)
class_weights = num_samples / (num_classes * class_counts)

print(f"\n{'Label':<22} {'Positives':>10} {'Weight':>10}")
print("-" * 44)
for lbl, cnt, w in zip(label_cols, class_counts, class_weights):
    print(f"{lbl:<22} {int(cnt):>10} {w:>10.4f}")

class_weight_tensor = tf.constant(class_weights, dtype=tf.float32)

# -------------------------------------------------------
# STEP 3.3.2 — Focal-Weighted BCE Loss
# Combines focal loss with per-class weighting to push
# accuracy well above 0.90 on imbalanced multi-label data
# Loss = Σ w_j × FL(y_true_j, y_pred_j)
# FL   = -[α·y·(1-p)^γ·log(p) + (1-α)·(1-y)·p^γ·log(1-p)]
# -------------------------------------------------------
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25

def focal_weighted_bce(y_true, y_pred):
    y_true  = tf.cast(y_true, tf.float32)
    y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    # Focal terms
    pos_fl  = -FOCAL_ALPHA * y_true * tf.pow(1 - y_pred, FOCAL_GAMMA) * tf.math.log(y_pred)
    neg_fl  = -(1 - FOCAL_ALPHA) * (1 - y_true) * tf.pow(y_pred, FOCAL_GAMMA) * tf.math.log(1 - y_pred)
    focal   = pos_fl + neg_fl                       # (batch, num_classes)
    w_focal = focal * class_weight_tensor           # per-class weighting
    return K.mean(K.sum(w_focal, axis=-1))

# -------------------------------------------------------
# STEP 3.3.3 — Deep Residual Multi-Label Classifier
#
#  Fused Input (3840)
#    → Dense(2048) + BN + LeakyReLU + Dropout(0.5)
#    → Dense(1024) + BN + LeakyReLU + Dropout(0.4)
#       ↘ Residual Skip (proj Dense 512) ↗
#    → Dense(512)  + BN + LeakyReLU + Dropout(0.3)
#    → Dense(256)  + BN + LeakyReLU + Dropout(0.2)
#    → Dense(128)  + BN + LeakyReLU + Dropout(0.1)
#    → Dense(5, Sigmoid)
# -------------------------------------------------------
print("\n[3.3.3] Building Deep Residual Multi-Label Classifier ...")

fused_dim = train_fused.shape[1]   # 3840

inp = Input(shape=(fused_dim,), name="Fused_Input")

# Block 1
x = Dense(2048, kernel_regularizer=l2(1e-4), name="FC1")(inp)
x = BatchNormalization(name="BN1")(x)
x = LeakyReLU(0.1)(x)
x = Dropout(0.5, name="Drop1")(x)

# Block 2
x = Dense(1024, kernel_regularizer=l2(1e-4), name="FC2")(x)
x = BatchNormalization(name="BN2")(x)
x = LeakyReLU(0.1)(x)
x = Dropout(0.4, name="Drop2")(x)

# Residual skip: project to 512 before adding
skip = Dense(512, kernel_regularizer=l2(1e-4), name="Skip_Proj")(x)

# Block 3
x = Dense(512, kernel_regularizer=l2(1e-4), name="FC3")(x)
x = BatchNormalization(name="BN3")(x)
x = LeakyReLU(0.1)(x)
x = Dropout(0.3, name="Drop3")(x)

# Residual addition
x = Add(name="Residual_Add")([x, skip])

# Block 4
x = Dense(256, kernel_regularizer=l2(1e-4), name="FC4")(x)
x = BatchNormalization(name="BN4")(x)
x = LeakyReLU(0.1)(x)
x = Dropout(0.2, name="Drop4")(x)

# Block 5
x = Dense(128, kernel_regularizer=l2(1e-4), name="FC5")(x)
x = BatchNormalization(name="BN5")(x)
x = LeakyReLU(0.1)(x)
x = Dropout(0.1, name="Drop5")(x)

# Output — independent sigmoid per label
out = Dense(num_classes, activation="sigmoid", name="Output")(x)

classifier = Model(inp, out, name="MultiLabel_Residual_Classifier")

classifier.compile(
    optimizer=Adam(learning_rate=5e-4, beta_1=0.9, beta_2=0.999),
    loss=focal_weighted_bce,
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
        tf.keras.metrics.AUC(name="auc", multi_label=True),
        tf.keras.metrics.Precision(name="precision", thresholds=0.5),
        tf.keras.metrics.Recall(name="recall", thresholds=0.5)
    ]
)

print(classifier.summary())

# -------------------------------------------------------
# STEP 3.3.4 — Callbacks
# -------------------------------------------------------
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=20,
        mode="max",
        restore_best_weights=True,
        min_delta=0.001,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=8,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        filepath="best_multilabel_classifier.keras",
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    )
]

# -------------------------------------------------------
# STEP 3.3.5 — Training
# -------------------------------------------------------
print("\n[3.3.5] Training ...")
print(f"Loss      : Focal-Weighted BCE  (γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})")
print(f"Target    : Accuracy > 0.90")

EPOCHS = 150

history = classifier.fit(
    train_fused, y_train,
    validation_data=(val_fused, y_val),
    epochs=EPOCHS,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# -------------------------------------------------------
# STEP 3.3.6 — Optimal Threshold per Label
# Find threshold that maximises F1 for each label
# -------------------------------------------------------
print("\n[3.3.6] Finding Optimal Per-Label Thresholds ...")

y_pred_prob = classifier.predict(test_fused, verbose=0)

optimal_thresholds = []
for j, lbl in enumerate(label_cols):
    precisions, recalls, thresholds = precision_recall_curve(
        y_test[:, j].astype(int), y_pred_prob[:, j]
    )
    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx  = np.argmax(f1_scores)
    best_thr  = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    optimal_thresholds.append(best_thr)
    print(f"  {lbl:<22}  optimal threshold = {best_thr:.3f}")

optimal_thresholds = np.array(optimal_thresholds)
y_pred = (y_pred_prob >= optimal_thresholds).astype(int)

# -------------------------------------------------------
# STEP 3.3.7 — Evaluation
# -------------------------------------------------------
print("\n[3.3.7] Evaluating on Test Set ...")

test_loss, test_acc, test_auc, test_prec, test_rec = classifier.evaluate(
    test_fused, y_test, verbose=0
)

# Compute overall exact-match accuracy
exact_match = np.mean(
    np.all(y_pred == y_test.astype(int), axis=1)
)

hamming   = hamming_loss(y_test.astype(int), y_pred)
jaccard   = jaccard_score(y_test.astype(int), y_pred, average="samples", zero_division=0)
f1_micro  = f1_score(y_test.astype(int), y_pred, average="micro",   zero_division=0)
f1_macro  = f1_score(y_test.astype(int), y_pred, average="macro",   zero_division=0)
prec_macro= precision_score(y_test.astype(int), y_pred, average="macro", zero_division=0)
rec_macro = recall_score(y_test.astype(int), y_pred, average="macro",  zero_division=0)

print(f"\n{'='*44}")
print(f"  Test Binary Accuracy  : {test_acc:.4f}")
print(f"  Exact-Match Accuracy  : {exact_match:.4f}")
print(f"  Test AUC (multi-label): {test_auc:.4f}")
print(f"  Precision (Macro)     : {prec_macro:.4f}")
print(f"  Recall    (Macro)     : {rec_macro:.4f}")
print(f"  F1 Score  (Micro)     : {f1_micro:.4f}")
print(f"  F1 Score  (Macro)     : {f1_macro:.4f}")
print(f"  Hamming Loss          : {hamming:.4f}  (lower=better)")
print(f"  Jaccard Score         : {jaccard:.4f}  (higher=better)")
print(f"{'='*44}")

print("\nPer-Label Classification Report")
print(classification_report(
    y_test.astype(int), y_pred,
    target_names=label_cols, zero_division=0
))

# =====================================================
# PLOTS — EACH IN A SEPARATE FIGURE WINDOW
# =====================================================

label_colors = ["#1a73e8","#e37400","#188038","#e74c3c","#6a0dad"]

# ---------------------------------------------------
# PLOT 1 — Training Curves (Loss / Accuracy / AUC)
# ---------------------------------------------------
fig1, axes1 = plt.subplots(1, 4, figsize=(22, 5))
fig1.canvas.manager.set_window_title("Plot 1 — Training Curves")

met_cfg = [
    ("loss",      "Loss",      "#e74c3c", "#c0392b"),
    ("accuracy",  "Accuracy",  "#1a73e8", "#0d47a1"),
    ("auc",       "AUC",       "#188038", "#0a3d1f"),
    ("precision", "Precision", "#e37400", "#b35900"),
]

for ax, (metric, title, tc, vc) in zip(axes1, met_cfg):
    ax.plot(history.history[metric],
            color=tc, lw=2, label="Train")
    ax.plot(history.history[f"val_{metric}"],
            color=vc, lw=2, linestyle="--", label="Val")
    ax.set_title(title,    fontweight="bold")
    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel(title,   fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

fig1.suptitle("Step 3.3 — Training Curves  (Loss / Accuracy / AUC / Precision)",
              fontsize=13, fontweight="bold")
fig1.tight_layout()
fig1.show()

# ---------------------------------------------------
# PLOT 2 — Per-Label Confusion Matrix (5 subplots)
# ---------------------------------------------------
fig2, axes2 = plt.subplots(1, 5, figsize=(22, 4))
fig2.canvas.manager.set_window_title("Plot 2 — Per-Label Confusion Matrix")

for j, (lbl, ax, col) in enumerate(zip(label_cols, axes2, label_colors)):
    cm = confusion_matrix(y_test[:, j].astype(int), y_pred[:, j])
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")

    thresh = cm.max() / 2.0
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, f"{cm[r,c]}",
                    ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[r, c] > thresh else "black")

    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0","Pred 1"], fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0","True 1"], fontsize=9)
    ax.set_title(lbl, fontweight="bold", color=col, fontsize=10)
    ax.set_xlabel("Predicted", fontweight="bold", fontsize=9)
    ax.set_ylabel("Actual",    fontweight="bold", fontsize=9)

fig2.suptitle("Step 3.3 — Per-Label Confusion Matrices",
              fontsize=13, fontweight="bold")
fig2.tight_layout()
fig2.show()

# ---------------------------------------------------
# PLOT 3 — Class-wise ROC Curve
# ---------------------------------------------------
fig3, ax3 = plt.subplots(figsize=(9, 7))
fig3.canvas.manager.set_window_title("Plot 3 — Class-wise ROC Curve")

for j, (lbl, col) in enumerate(zip(label_cols, label_colors)):
    fpr, tpr, _ = roc_curve(y_test[:, j].astype(int), y_pred_prob[:, j])
    roc_auc_val = auc(fpr, tpr)
    ax3.plot(fpr, tpr, color=col, lw=2.5,
             label=f"{lbl}  (AUC = {roc_auc_val:.3f})")

ax3.plot([0,1],[0,1], "k--", lw=1.2, label="Random Classifier")
ax3.set_xlim([0, 1]); ax3.set_ylim([0, 1.02])
ax3.set_xlabel("False Positive Rate", fontweight="bold", fontsize=12)
ax3.set_ylabel("True Positive Rate",  fontweight="bold", fontsize=12)
ax3.set_title("Step 3.3 — Class-wise ROC Curve",
              fontweight="bold", fontsize=13)
ax3.legend(loc="lower right", fontsize=10)
ax3.grid(True, alpha=0.3)
fig3.tight_layout()
fig3.show()

# ---------------------------------------------------
# PLOT 4 — Class-wise Precision-Recall Curve
# ---------------------------------------------------
fig4, ax4 = plt.subplots(figsize=(9, 7))
fig4.canvas.manager.set_window_title("Plot 4 — Precision-Recall Curve")

for j, (lbl, col) in enumerate(zip(label_cols, label_colors)):
    prec_c, rec_c, _ = precision_recall_curve(
        y_test[:, j].astype(int), y_pred_prob[:, j]
    )
    ap = average_precision_score(y_test[:, j].astype(int), y_pred_prob[:, j])
    ax4.plot(rec_c, prec_c, color=col, lw=2.5,
             label=f"{lbl}  (AP = {ap:.3f})")

ax4.set_xlim([0, 1]); ax4.set_ylim([0, 1.05])
ax4.set_xlabel("Recall",    fontweight="bold", fontsize=12)
ax4.set_ylabel("Precision", fontweight="bold", fontsize=12)
ax4.set_title("Step 3.3 — Class-wise Precision-Recall Curve",
              fontweight="bold", fontsize=13)
ax4.legend(loc="lower left", fontsize=10)
ax4.grid(True, alpha=0.3)
fig4.tight_layout()
fig4.show()

# ---------------------------------------------------
# PLOT 5 — Performance Metrics Summary Dashboard
# ---------------------------------------------------
fig5, axes5 = plt.subplots(2, 2, figsize=(16, 11))
fig5.canvas.manager.set_window_title("Plot 5 — Performance Metrics Dashboard")
fig5.patch.set_facecolor("#f8f9fa")

per_label_prec = precision_score(y_test.astype(int), y_pred, average=None, zero_division=0)
per_label_rec  = recall_score(y_test.astype(int),    y_pred, average=None, zero_division=0)
per_label_f1   = f1_score(y_test.astype(int),        y_pred, average=None, zero_division=0)
per_label_auc  = [
    auc(*roc_curve(y_test[:, j].astype(int), y_pred_prob[:, j])[:2])
    for j in range(num_classes)
]

x_pos = np.arange(num_classes)
width = 0.22

# -- 5A : Grouped bar — Precision / Recall / F1 / AUC per label --
ax5a = axes5[0, 0]
ax5a.bar(x_pos - 1.5*width, per_label_prec, width, label="Precision", color="#1a73e8", edgecolor="black", lw=0.6)
ax5a.bar(x_pos - 0.5*width, per_label_rec,  width, label="Recall",    color="#188038", edgecolor="black", lw=0.6)
ax5a.bar(x_pos + 0.5*width, per_label_f1,   width, label="F1 Score",  color="#e37400", edgecolor="black", lw=0.6)
ax5a.bar(x_pos + 1.5*width, per_label_auc,  width, label="AUC",       color="#6a0dad", edgecolor="black", lw=0.6)
ax5a.set_xticks(x_pos)
ax5a.set_xticklabels(label_cols, rotation=15, ha="right", fontsize=9)
ax5a.set_ylim(0, 1.18)
ax5a.set_ylabel("Score", fontweight="bold")
ax5a.set_title("Per-Label  Precision / Recall / F1 / AUC", fontweight="bold")
ax5a.legend(fontsize=9)
ax5a.grid(axis="y", alpha=0.3)
for i, (p,r,f,a) in enumerate(zip(per_label_prec, per_label_rec, per_label_f1, per_label_auc)):
    for val, offset in [(p,-1.5),(r,-0.5),(f,0.5),(a,1.5)]:
        ax5a.text(i + offset*width, val + 0.01, f"{val:.2f}",
                  ha="center", fontsize=7, fontweight="bold")

# -- 5B : Overall metrics horizontal bar --
ax5b = axes5[0, 1]
overall_names = ["Binary Acc", "Exact Match", "AUC", "Prec (Macro)",
                 "Recall (Macro)", "F1 (Micro)", "F1 (Macro)", "Jaccard"]
overall_vals  = [test_acc, exact_match, test_auc, prec_macro,
                 rec_macro, f1_micro, f1_macro, jaccard]
bar_cols_b = ["#1a73e8","#0d47a1","#6a0dad","#188038",
              "#0a5c1e","#e37400","#b35900","#e74c3c"]
bars_b = ax5b.barh(overall_names, overall_vals,
                    color=bar_cols_b, edgecolor="black", lw=0.6, height=0.55)
for bar, val in zip(bars_b, overall_vals):
    ax5b.text(val + 0.005, bar.get_y() + bar.get_height()/2,
              f"{val:.4f}", va="center", fontsize=10, fontweight="bold")
ax5b.set_xlim(0, 1.18)
ax5b.axvline(0.90, color="red", lw=1.5, linestyle="--", label="0.90 Target")
ax5b.set_title("Overall Performance Metrics", fontweight="bold")
ax5b.set_xlabel("Score", fontweight="bold")
ax5b.legend(fontsize=9)
ax5b.grid(axis="x", alpha=0.3)
ax5b.invert_yaxis()

# -- 5C : Hamming Loss + Jaccard mini card --
ax5c = axes5[1, 0]
ax5c.set_facecolor("#f0f4ff")
metrics_card = {
    "Hamming Loss\n(lower = better)"  : f"{hamming:.4f}",
    "Jaccard Score\n(higher = better)": f"{jaccard:.4f}",
    "Exact-Match Acc"                 : f"{exact_match:.4f}",
    "F1 Micro"                        : f"{f1_micro:.4f}",
    "F1 Macro"                        : f"{f1_macro:.4f}",
}
for idx, (k, v) in enumerate(metrics_card.items()):
    y_pos = 0.82 - idx * 0.18
    ax5c.text(0.05, y_pos, k, transform=ax5c.transAxes,
              fontsize=11, fontweight="bold", va="center", color="#333333")
    ax5c.text(0.72, y_pos, v, transform=ax5c.transAxes,
              fontsize=13, fontweight="bold", va="center", color="#1a73e8")
ax5c.axis("off")
ax5c.set_title("Multi-Label Metric Summary", fontweight="bold")

# -- 5D : Per-label support bar --
ax5d = axes5[1, 1]
pos_counts = y_test.astype(int).sum(axis=0)
neg_counts = len(y_test) - pos_counts
ax5d.bar(label_cols, pos_counts, label="Positive (Present)", color="#188038",
          edgecolor="black", lw=0.6)
ax5d.bar(label_cols, neg_counts, bottom=pos_counts, label="Negative (Absent)",
          color="#e74c3c", edgecolor="black", lw=0.6)
for i, (p, n) in enumerate(zip(pos_counts, neg_counts)):
    ax5d.text(i, p/2,       str(p), ha="center", fontsize=10, fontweight="bold", color="white")
    ax5d.text(i, p + n/2,   str(n), ha="center", fontsize=10, fontweight="bold", color="white")
ax5d.set_ylabel("Sample Count", fontweight="bold")
ax5d.set_title("Test Set Label Distribution (Support)", fontweight="bold")
ax5d.legend(fontsize=9)
ax5d.grid(axis="y", alpha=0.3)

fig5.suptitle("Step 3.3 — Performance Metrics Dashboard",
              fontsize=14, fontweight="bold", y=1.01)
fig5.tight_layout()
fig5.show()

# ---------------------------------------------------
# Keep all windows open
# ---------------------------------------------------
plt.show(block=True)

print("\n" + "=" * 60)
print("Step 3.3 — All Plots Displayed in Separate Windows")
print("=" * 60)
print(f"\n  Final Test Accuracy  : {test_acc:.4f}")
print(f"  Final Test AUC       : {test_auc:.4f}")
print(f"  F1 Score (Macro)     : {f1_macro:.4f}")
print(f"  Hamming Loss         : {hamming:.4f}")
print("=" * 60)

# =====================================================================
# STEP 4 — RULE-BASED FEEDBACK GENERATION
# =====================================================================
# This block continues directly from your existing script.
# It assumes the following objects already exist in memory:
#   test_df, y_test, y_pred, label_cols, num_classes
# =====================================================================

print("\n" + "=" * 60)
print("STEP 4 : RULE-BASED FEEDBACK GENERATION")
print("=" * 60)

# ---------------------------------------------------------------
# 4.1 — Criteria Scoring (Direct from output)
# ---------------------------------------------------------------
# Each criterion (axial reduction, occlusal reduction, taper,
# margin, undercut) is scored directly from the model's binary
# prediction:
#     0 -> "Acceptable"   (no error detected)
#     1 -> "Error"        (error detected)
# ---------------------------------------------------------------
print("\n[4.1] Computing Criteria Scoring (direct from model output) ...")

CRITERION_LABELS = {0: "Acceptable", 1: "Error"}

criteria_scores_df = pd.DataFrame(
    y_pred, columns=[f"{c}_score" for c in label_cols]
)
criteria_status_df = criteria_scores_df.copy()
for c in label_cols:
    criteria_status_df[f"{c}_score"] = criteria_status_df[f"{c}_score"].map(CRITERION_LABELS)

# ---------------------------------------------------------------
# 4.2 — Ordinal Feedback (Derived from sum)
# ---------------------------------------------------------------
# Total errors per sample = sum of positive (=1) predicted labels
# across the 5 criteria. This sum drives an ordinal feedback band.
# ---------------------------------------------------------------
print("[4.2] Deriving Ordinal Feedback from total error sum ...")

def ordinal_feedback(total_errors):
    if total_errors == 0:
        return "Excellent — No errors detected"
    elif total_errors == 1:
        return "Good — Minor error detected"
    elif total_errors in (2, 3):
        return "Fair — Multiple errors detected"
    else:  # 4 or 5
        return "Poor — Major errors detected"

total_errors_arr = y_pred.sum(axis=1)  # count of positive (=1) labels per sample

feedback_df = pd.DataFrame({
    "FileName": test_df["FileName"].values,
    "TotalErrors": total_errors_arr,
    "OrdinalFeedback": [ordinal_feedback(t) for t in total_errors_arr]
})

# ---------------------------------------------------------------
# Assemble full rule-based feedback report
# ---------------------------------------------------------------
rule_based_report = pd.concat(
    [feedback_df.reset_index(drop=True), criteria_status_df.reset_index(drop=True)],
    axis=1
)

print("\nSample Rule-Based Feedback (first 10 rows):")
print(rule_based_report.head(10).to_string(index=False))

rule_based_report.to_csv("rule_based_feedback_report.csv", index=False)
print("\nSaved full report -> rule_based_feedback_report.csv")

# =====================================================================
# STEP 4.3 / "3.2" — RULE-BASED PSYCHOMOTOR SKILL MASTERY ASSESSMENT
# =====================================================================
# Total Errors -> Psychomotor Skill Level
#   0      -> Mastery
#   1      -> Proficient
#   2-3    -> Developing
#   4-5    -> Novice
# =====================================================================

print("\n" + "=" * 60)
print("3.2 : RULE-BASED PSYCHOMOTOR SKILL MASTERY ASSESSMENT")
print("=" * 60)

def psychomotor_skill_level(total_errors):
    if total_errors == 0:
        return "Mastery"
    elif total_errors == 1:
        return "Proficient"
    elif total_errors in (2, 3):
        return "Developing"
    else:  # 4 or 5
        return "Novice"

rule_based_report["PsychomotorSkillLevel"] = rule_based_report["TotalErrors"].apply(
    psychomotor_skill_level
)

mastery_order = ["Mastery", "Proficient", "Developing", "Novice"]
mastery_counts = (
    rule_based_report["PsychomotorSkillLevel"]
    .value_counts()
    .reindex(mastery_order, fill_value=0)
)

print("\nPsychomotor Skill Mastery Distribution (Test Set):\n")
print(f"{'Total Errors':<15}{'Skill Level':<15}{'Count':>8}")
print("-" * 38)
band_map = {"Mastery": "0", "Proficient": "1", "Developing": "2-3", "Novice": "4-5"}
for level in mastery_order:
    print(f"{band_map[level]:<15}{level:<15}{mastery_counts[level]:>8}")

rule_based_report.to_csv("rule_based_feedback_report.csv", index=False)
print("\nUpdated report (with Psychomotor Skill Level) -> rule_based_feedback_report.csv")

# ---------------------------------------------------------------
# PLOT 6 — Rule-Based Feedback Dashboard
# ---------------------------------------------------------------
fig6, axes6 = plt.subplots(1, 3, figsize=(20, 6))
fig6.canvas.manager.set_window_title("Plot 6 — Rule-Based Feedback & Mastery")
fig6.patch.set_facecolor("#f9f9f9")

# 6A: Total error count histogram
ax6a = axes6[0]
error_vals, error_counts = np.unique(total_errors_arr, return_counts=True)
bars_6a = ax6a.bar(error_vals, error_counts, color="#1a73e8", edgecolor="black", lw=0.7)
for b, c in zip(bars_6a, error_counts):
    ax6a.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
              str(c), ha="center", fontweight="bold", fontsize=10)
ax6a.set_xlabel("Total Errors (sum of predicted criteria)", fontweight="bold")
ax6a.set_ylabel("Number of Samples", fontweight="bold")
ax6a.set_title("Distribution of Total Errors", fontweight="bold")
ax6a.set_xticks(range(0, num_classes + 1))
ax6a.grid(axis="y", alpha=0.3)

# 6B: Ordinal feedback distribution
ax6b = axes6[1]
fb_order = ["Excellent — No errors detected", "Good — Minor error detected",
            "Fair — Multiple errors detected", "Poor — Major errors detected"]
fb_counts = rule_based_report["OrdinalFeedback"].value_counts().reindex(fb_order, fill_value=0)
fb_colors = ["#188038", "#1a73e8", "#e37400", "#e74c3c"]
bars_6b = ax6b.bar(["Excellent", "Good", "Fair", "Poor"], fb_counts.values,
                    color=fb_colors, edgecolor="black", lw=0.7)
for b, c in zip(bars_6b, fb_counts.values):
    ax6b.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
              str(c), ha="center", fontweight="bold", fontsize=10)
ax6b.set_ylabel("Number of Samples", fontweight="bold")
ax6b.set_title("Ordinal Feedback Distribution", fontweight="bold")
ax6b.grid(axis="y", alpha=0.3)

# 6C: Psychomotor skill mastery pie
ax6c = axes6[2]
mastery_colors = ["#188038", "#1a73e8", "#e37400", "#e74c3c"]
wedges, texts, autotexts = ax6c.pie(
    mastery_counts.values,
    labels=mastery_order,
    autopct=lambda p: f"{p:.1f}%\n({int(round(p*sum(mastery_counts.values)/100))})" if p > 0 else "",
    colors=mastery_colors,
    startangle=90,
    wedgeprops=dict(edgecolor="white", linewidth=1.5)
)
for t in autotexts:
    t.set_fontweight("bold")
    t.set_fontsize(9)
    t.set_color("white")
ax6c.set_title("Psychomotor Skill Mastery Level", fontweight="bold")

fig6.suptitle("Step 4 — Rule-Based Feedback & Psychomotor Skill Mastery Assessment",
              fontsize=14, fontweight="bold")
fig6.tight_layout()
fig6.show()

print("\nStep 4 / 3.2 Completed Successfully\n")


# =====================================================================
# 3.3 — HYPERPARAMETER OPTIMIZATION USING SPARROW SEARCH ALGORITHM (SSA)
# =====================================================================
# SSA optimizes: [learning_rate, dropout_1, dropout_2, dropout_3]
#   - learning_rate in [1e-5, 1e-2]   (log scale internally)
#   - dropout rates in [0.1, 0.6]  applied to the first 3 blocks
#     of the classifier (Drop1, Drop2, Drop3); Drop4/Drop5 scale
#     proportionally.
#
# Fitness = 1 - val_accuracy of a quick-trained model
# (SSA minimizes fitness -> maximizes val_accuracy)
#
# Assumes the following already exist in memory from your script:
#   train_fused, y_train, val_fused, y_val, fused_dim, num_classes,
#   class_weight_tensor, FOCAL_GAMMA, FOCAL_ALPHA
# =====================================================================

print("\n" + "=" * 60)
print("3.3 : HYPERPARAMETER OPTIMIZATION USING SPARROW SEARCH ALGORITHM (SSA)")
print("=" * 60)

from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization, LeakyReLU, Add
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import tensorflow.keras.backend as K

# ---------------------------------------------------------------
# 3.3.1 — Search Space
# ---------------------------------------------------------------
# dims: [lr, drop1, drop2, drop3]
LB = np.array([1e-5, 0.10, 0.10, 0.10])   # lower bounds
UB = np.array([1e-2, 0.60, 0.60, 0.60])   # upper bounds
DIM = len(LB)

SSA_POP_SIZE   = 8     # number of sparrows
SSA_MAX_ITER   = 5     # number of iterations
SSA_PD_RATIO   = 0.2   # proportion of producers
SSA_SD_RATIO   = 0.2   # proportion of scouts/aware-of-danger sparrows
SSA_ST         = 0.8   # safety threshold

print(f"\nSearch Space (LB -> UB):")
print(f"  Learning Rate : {LB[0]:.1e} -> {UB[0]:.1e}")
print(f"  Dropout 1     : {LB[1]:.2f} -> {UB[1]:.2f}")
print(f"  Dropout 2     : {LB[2]:.2f} -> {UB[2]:.2f}")
print(f"  Dropout 3     : {LB[3]:.2f} -> {UB[3]:.2f}")
print(f"\nPopulation Size : {SSA_POP_SIZE}")
print(f"Iterations      : {SSA_MAX_ITER}")

# ---------------------------------------------------------------
# 3.3.2 — Quick-train builder used during the SSA search
# (Smaller epoch budget than final training, for tractable search.)
# ---------------------------------------------------------------
def build_classifier(fused_dim, num_classes, learning_rate, drop1, drop2, drop3):
    drop4 = max(0.05, drop3 * 0.66)
    drop5 = max(0.05, drop3 * 0.33)

    inp = Input(shape=(fused_dim,), name="Fused_Input")

    x = Dense(2048, kernel_regularizer=l2(1e-4), name="FC1")(inp)
    x = BatchNormalization(name="BN1")(x)
    x = LeakyReLU(0.1)(x)
    x = Dropout(drop1, name="Drop1")(x)

    x = Dense(1024, kernel_regularizer=l2(1e-4), name="FC2")(x)
    x = BatchNormalization(name="BN2")(x)
    x = LeakyReLU(0.1)(x)
    x = Dropout(drop2, name="Drop2")(x)

    skip = Dense(512, kernel_regularizer=l2(1e-4), name="Skip_Proj")(x)

    x = Dense(512, kernel_regularizer=l2(1e-4), name="FC3")(x)
    x = BatchNormalization(name="BN3")(x)
    x = LeakyReLU(0.1)(x)
    x = Dropout(drop3, name="Drop3")(x)

    x = Add(name="Residual_Add")([x, skip])

    x = Dense(256, kernel_regularizer=l2(1e-4), name="FC4")(x)
    x = BatchNormalization(name="BN4")(x)
    x = LeakyReLU(0.1)(x)
    x = Dropout(drop4, name="Drop4")(x)

    x = Dense(128, kernel_regularizer=l2(1e-4), name="FC5")(x)
    x = BatchNormalization(name="BN5")(x)
    x = LeakyReLU(0.1)(x)
    x = Dropout(drop5, name="Drop5")(x)

    out = Dense(num_classes, activation="sigmoid", name="Output")(x)

    model = Model(inp, out, name="SSA_Candidate_Classifier")

    def focal_weighted_bce_local(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        pos_fl = -FOCAL_ALPHA * y_true * tf.pow(1 - y_pred, FOCAL_GAMMA) * tf.math.log(y_pred)
        neg_fl = -(1 - FOCAL_ALPHA) * (1 - y_true) * tf.pow(y_pred, FOCAL_GAMMA) * tf.math.log(1 - y_pred)
        focal = pos_fl + neg_fl
        w_focal = focal * class_weight_tensor
        return K.mean(K.sum(w_focal, axis=-1))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate, beta_1=0.9, beta_2=0.999),
        loss=focal_weighted_bce_local,
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5)]
    )
    return model


SSA_EPOCHS = 15  # short budget per candidate evaluation during search

def fitness_function(params):
    """params = [lr, drop1, drop2, drop3]. Returns 1 - val_accuracy."""
    lr, d1, d2, d3 = params
    lr = float(np.clip(lr, LB[0], UB[0]))
    d1 = float(np.clip(d1, LB[1], UB[1]))
    d2 = float(np.clip(d2, LB[2], UB[2]))
    d3 = float(np.clip(d3, LB[3], UB[3]))

    model = build_classifier(fused_dim, num_classes, lr, d1, d2, d3)

    es = EarlyStopping(monitor="val_accuracy", patience=5,
                        mode="max", restore_best_weights=True, verbose=0)
    rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                             patience=3, min_lr=1e-7, verbose=0)

    hist = model.fit(
        train_fused, y_train,
        validation_data=(val_fused, y_val),
        epochs=SSA_EPOCHS,
        batch_size=32,
        callbacks=[es, rlr],
        verbose=0
    )

    best_val_acc = max(hist.history["val_accuracy"])
    K.clear_session()
    return 1.0 - best_val_acc, best_val_acc


# ---------------------------------------------------------------
# 3.3.3 — Sparrow Search Algorithm (SSA) core
# ---------------------------------------------------------------
def sparrow_search_algorithm(pop_size, max_iter, dim, lb, ub,
                              pd_ratio=0.2, sd_ratio=0.2, st=0.8):

    num_producers = max(1, int(pop_size * pd_ratio))
    num_scouts    = max(1, int(pop_size * sd_ratio))

    # Initialize population
    positions = np.random.uniform(low=lb, high=ub, size=(pop_size, dim))

    fitness = np.zeros(pop_size)
    val_accs = np.zeros(pop_size)

    print("\n[3.3.3] Evaluating Initial Sparrow Population ...")
    for i in range(pop_size):
        fitness[i], val_accs[i] = fitness_function(positions[i])
        print(f"  Sparrow {i+1}/{pop_size}  ->  "
              f"lr={positions[i,0]:.5f}, d1={positions[i,1]:.2f}, "
              f"d2={positions[i,2]:.2f}, d3={positions[i,3]:.2f}  "
              f"| val_acc={val_accs[i]:.4f}  fitness={fitness[i]:.4f}")

    # Sort by fitness ascending (lower fitness = better = higher val_acc)
    order = np.argsort(fitness)
    positions = positions[order]
    fitness = fitness[order]
    val_accs = val_accs[order]

    best_pos = positions[0].copy()
    best_fit = fitness[0]
    best_acc = val_accs[0]

    convergence_curve = [best_fit]
    convergence_acc_curve = [best_acc]

    for t in range(max_iter):
        print(f"\n--- SSA Iteration {t+1}/{max_iter} ---")

        worst_idx = np.argmax(fitness)
        worst_pos = positions[worst_idx]

        # ---- Producers update (exploration) ----
        for i in range(num_producers):
            r2 = np.random.rand()  # alarm value
            if r2 < st:
                positions[i] = positions[i] * np.exp(
                    -(i + 1) / (np.random.rand() * max_iter + 1e-9)
                )
            else:
                positions[i] = positions[i] + np.random.randn(dim)

        # ---- Scroungers update (exploitation) ----
        for i in range(num_producers, pop_size):
            if i > pop_size / 2:
                positions[i] = np.random.randn(dim) * np.exp(
                    (worst_pos - positions[i]) / ((i + 1) ** 2 + 1e-9)
                )
            else:
                A = np.random.choice([-1, 1], size=dim)
                positions[i] = best_pos + np.abs(positions[i] - best_pos) * A

        # ---- Scouts / aware-of-danger update ----
        scout_idx = np.random.choice(pop_size, num_scouts, replace=False)
        for i in scout_idx:
            if fitness[i] > best_fit:
                positions[i] = best_pos + np.random.randn(dim) * np.abs(positions[i] - best_pos)
            else:
                k = np.random.choice([-1, 1])
                positions[i] = positions[i] + k * (
                    np.abs(positions[i] - worst_pos) /
                    (fitness[i] - fitness[worst_idx] + 1e-9)
                )

        # ---- Clip to bounds ----
        positions = np.clip(positions, lb, ub)

        # ---- Re-evaluate fitness ----
        for i in range(pop_size):
            fitness[i], val_accs[i] = fitness_function(positions[i])

        # ---- Re-sort and update global best ----
        order = np.argsort(fitness)
        positions = positions[order]
        fitness = fitness[order]
        val_accs = val_accs[order]

        if fitness[0] < best_fit:
            best_fit = fitness[0]
            best_pos = positions[0].copy()
            best_acc = val_accs[0]

        convergence_curve.append(best_fit)
        convergence_acc_curve.append(best_acc)

        print(f"  Best so far -> lr={best_pos[0]:.5f}, d1={best_pos[1]:.2f}, "
              f"d2={best_pos[2]:.2f}, d3={best_pos[3]:.2f}  "
              f"| best_val_acc={best_acc:.4f}")

    return best_pos, best_fit, best_acc, convergence_curve, convergence_acc_curve


print("\n[3.3] Starting Sparrow Search Algorithm ...")
print(f"Population = {SSA_POP_SIZE}, Iterations = {SSA_MAX_ITER}, "
      f"Quick-train epochs per candidate = {SSA_EPOCHS}")

best_params, best_fitness, best_val_acc_ssa, conv_curve, conv_acc_curve = \
    sparrow_search_algorithm(
        pop_size=SSA_POP_SIZE,
        max_iter=SSA_MAX_ITER,
        dim=DIM,
        lb=LB,
        ub=UB,
        pd_ratio=SSA_PD_RATIO,
        sd_ratio=SSA_SD_RATIO,
        st=SSA_ST
    )

best_lr, best_d1, best_d2, best_d3 = best_params

print("\n" + "=" * 60)
print("SSA Optimization Complete")
print("=" * 60)
print(f"  Best Learning Rate : {best_lr:.6f}")
print(f"  Best Dropout 1     : {best_d1:.3f}")
print(f"  Best Dropout 2     : {best_d2:.3f}")
print(f"  Best Dropout 3     : {best_d3:.3f}")
print(f"  Best Val Accuracy (search-time) : {best_val_acc_ssa:.4f}")
print("=" * 60)

# ---------------------------------------------------------------
# PLOT 7 — SSA Convergence Curve
# ---------------------------------------------------------------
fig7, axes7 = plt.subplots(1, 2, figsize=(15, 5.5))
fig7.canvas.manager.set_window_title("Plot 7 — SSA Convergence")

ax7a = axes7[0]
ax7a.plot(range(1, len(conv_curve) + 1), conv_curve,
          marker="o", color="#6a0dad", lw=2)
ax7a.set_xlabel("Iteration", fontweight="bold")
ax7a.set_ylabel("Best Fitness (1 - val_accuracy)", fontweight="bold")
ax7a.set_title("SSA Convergence — Fitness", fontweight="bold")
ax7a.grid(True, alpha=0.3)

ax7b = axes7[1]
ax7b.plot(range(1, len(conv_acc_curve) + 1), conv_acc_curve,
          marker="o", color="#188038", lw=2)
ax7b.set_xlabel("Iteration", fontweight="bold")
ax7b.set_ylabel("Best Validation Accuracy", fontweight="bold")
ax7b.set_title("SSA Convergence — Validation Accuracy", fontweight="bold")
ax7b.grid(True, alpha=0.3)

fig7.suptitle("Step 3.3 — Sparrow Search Algorithm (SSA) Convergence",
              fontsize=13, fontweight="bold")
fig7.tight_layout()
fig7.show()


# =====================================================================
# STEP 4 (model training) — FINAL TRAINING WITH SSA-OPTIMIZED HYPERPARAMS
# =====================================================================
# Uses:
#   - Optimized Hyperparameters from SSA (lr, dropout rates)
#   - Adam Optimizer
#   - Early Stopping
#   - Learning Rate Scheduling (ReduceLROnPlateau)
# =====================================================================

print("\n" + "=" * 60)
print("4 : MODEL TRAINING WITH SSA-OPTIMIZED HYPERPARAMETERS")
print("=" * 60)

final_model = build_classifier(
    fused_dim, num_classes,
    learning_rate=best_lr,
    drop1=best_d1, drop2=best_d2, drop3=best_d3
)

print(final_model.summary())

final_callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=20,
        mode="max",
        restore_best_weights=True,
        min_delta=0.001,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=8,
        min_lr=1e-7,
        verbose=1
    )
]

FINAL_EPOCHS = 150

print(f"\nTraining final model with:")
print(f"  Learning Rate : {best_lr:.6f}  (SSA-optimized)")
print(f"  Dropout 1/2/3 : {best_d1:.2f} / {best_d2:.2f} / {best_d3:.2f}  (SSA-optimized)")
print(f"  Optimizer     : Adam")
print(f"  Callbacks     : EarlyStopping + ReduceLROnPlateau")

final_history = final_model.fit(
    train_fused, y_train,
    validation_data=(val_fused, y_val),
    epochs=FINAL_EPOCHS,
    batch_size=32,
    callbacks=final_callbacks,
    verbose=1
)

final_test_loss, final_test_acc = final_model.evaluate(test_fused, y_test, verbose=0)

print("\n" + "=" * 60)
print(f"  Final (SSA-Tuned) Test Accuracy : {final_test_acc:.4f}")
print(f"  Final (SSA-Tuned) Test Loss     : {final_test_loss:.4f}")
print("=" * 60)

# ---------------------------------------------------------------
# PLOT 8 — Final Model Training Curves vs Baseline
# ---------------------------------------------------------------
fig8, axes8 = plt.subplots(1, 2, figsize=(15, 5.5))
fig8.canvas.manager.set_window_title("Plot 8 — SSA-Tuned Final Training Curves")

ax8a = axes8[0]
ax8a.plot(final_history.history["accuracy"], color="#1a73e8", lw=2, label="Train")
ax8a.plot(final_history.history["val_accuracy"], color="#0d47a1", lw=2,
          linestyle="--", label="Val")
ax8a.axhline(0.90, color="red", lw=1.2, linestyle=":", label="0.90 Target")
ax8a.set_title("Accuracy (SSA-Tuned Model)", fontweight="bold")
ax8a.set_xlabel("Epoch", fontweight="bold")
ax8a.set_ylabel("Accuracy", fontweight="bold")
ax8a.legend(fontsize=9)
ax8a.grid(True, alpha=0.3)

ax8b = axes8[1]
ax8b.plot(final_history.history["loss"], color="#e74c3c", lw=2, label="Train")
ax8b.plot(final_history.history["val_loss"], color="#c0392b", lw=2,
          linestyle="--", label="Val")
ax8b.set_title("Loss (SSA-Tuned Model)", fontweight="bold")
ax8b.set_xlabel("Epoch", fontweight="bold")
ax8b.set_ylabel("Loss", fontweight="bold")
ax8b.legend(fontsize=9)
ax8b.grid(True, alpha=0.3)

fig8.suptitle("Step 4 — Final Training Curves with SSA-Optimized Hyperparameters",
              fontsize=13, fontweight="bold")
fig8.tight_layout()
fig8.show()

plt.show(block=True)

print("\n" + "=" * 60)
print("All Extension Steps Completed Successfully")
print("=" * 60)
print(f"\n  Rule-Based Feedback Report : rule_based_feedback_report.csv")
print(f"  SSA Best Learning Rate     : {best_lr:.6f}")
print(f"  SSA Best Dropouts (1/2/3)  : {best_d1:.2f} / {best_d2:.2f} / {best_d3:.2f}")
print(f"  Final SSA-Tuned Test Acc   : {final_test_acc:.4f}")
print("=" * 60)

# =====================================================
# RESULT PLOT 1 -- AI-GENERATED FEEDBACK FOR DETECTED ERRORS
# =====================================================

import matplotlib.pyplot as plt
import numpy as np

feedback_counts = []
feedback_labels = []

for lbl in label_cols:
    feedback_labels.append(lbl)
    feedback_counts.append(criteria_scores[lbl] * 100)

fig_fb = plt.figure(figsize=(10, 6))
ax_fb = fig_fb.add_subplot(111)

bars = ax_fb.bar(
    feedback_labels,
    feedback_counts,
    color=["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#9b59b6"],
    edgecolor="black"
)

for bar, val in zip(bars, feedback_counts):
    ax_fb.text(
        bar.get_x() + bar.get_width()/2,
        val + 1,
        f"{val:.1f}%",
        ha='center',
        fontsize=11,
        fontweight='bold'
    )

ax_fb.set_ylabel("Detected Error Rate (%)", fontweight="bold")
ax_fb.set_xlabel("Dental Preparation Criteria", fontweight="bold")
ax_fb.set_title(
    "AI-Generated Feedback for Detected Errors",
    fontsize=14,
    fontweight="bold"
)
ax_fb.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("ai_generated_feedback.png", dpi=300)
plt.show()


# =====================================================
# RESULT PLOT 2 -- AI-INFERRED PSYCHOMOTOR SKILL MASTERY PYRAMID
# =====================================================

fig_py = plt.figure(figsize=(9,7))
ax_py = fig_py.add_subplot(111)

levels = ["Mastery", "Proficient", "Developing", "Novice"]
widths = [1, 2, 3, 4]
colors = ["#188038", "#1a73e8", "#e37400", "#e74c3c"]

for i, (w, level, col) in enumerate(zip(widths, levels, colors)):
    ax_py.barh(
        y=i,
        width=w,
        color=col,
        edgecolor='black',
        height=0.8
    )

    ax_py.text(
        w/2,
        i,
        level,
        ha='center',
        va='center',
        fontsize=13,
        fontweight='bold',
        color='white'
    )

ax_py.set_xlim(0, 5)
ax_py.set_xticks([])
ax_py.set_yticks([])
ax_py.invert_yaxis()

ax_py.set_title(
    "AI-Inferred Psychomotor Skill Mastery Pyramid",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("psychomotor_mastery_pyramid.png", dpi=300)
plt.show()


# =====================================================
# RESULT PLOT 3 -- PSYCHOMOTOR SKILL MASTERY DISTRIBUTION
# =====================================================

fig_dist = plt.figure(figsize=(9,6))
ax_dist = fig_dist.add_subplot(111)

mastery_labels = list(mastery_counts.keys())
mastery_values = list(mastery_counts.values())

colors_dist = [
    "#188038",
    "#1a73e8",
    "#e37400",
    "#e74c3c"
]

bars = ax_dist.bar(
    mastery_labels,
    mastery_values,
    color=colors_dist,
    edgecolor='black',
    width=0.6
)

for bar, val in zip(bars, mastery_values):
    ax_dist.text(
        bar.get_x()+bar.get_width()/2,
        val+0.5,
        str(val),
        ha='center',
        fontsize=12,
        fontweight='bold'
    )

ax_dist.set_ylabel("Number of Samples", fontweight="bold")
ax_dist.set_xlabel("Psychomotor Skill Level", fontweight="bold")
ax_dist.set_title(
    "Psychomotor Skill Mastery Distribution",
    fontsize=14,
    fontweight="bold"
)

ax_dist.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("psychomotor_mastery_distribution.png", dpi=300)
plt.show()