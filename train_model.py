"""
Training & Evaluation Pipeline for Automated Plant Disease Detection.

Supports:
- Original PlantVillage directory structure (auto-detects nested PlantVillage/ folder)
- Baseline CNN and MobileNetV2 Transfer Learning architectures
- Stratified train / validation / test split (70% / 15% / 15%) with zero data leakage
- Training-only data augmentation (rotation, flip, zoom, brightness, contrast)
- EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
- Full test-set evaluation: Accuracy, Precision, Recall, F1-score, Confusion Matrix, Classification Report
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
EVAL_DIR = BASE_DIR / "static" / "images" / "evaluation"

IMG_SIZE = (224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
AUTOTUNE = tf.data.AUTOTUNE


def resolve_dataset_dir(dataset_dir: Path) -> Path:
    """
    Resolve the directory containing class folders.
    Handles Kaggle's `emmarex/plantdisease` zip structure where `PlantVillage/`
    may be nested inside `dataset/`.
    """
    if not dataset_dir.exists():
        return dataset_dir

    subdirs = [d for d in dataset_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    # If there is a single wrapper directory like PlantVillage/ or color/, descend into it
    if len(subdirs) == 1 and subdirs[0].name.lower() in {"plantvillage", "color", "raw", "segmented"}:
        nested = subdirs[0]
        nested_subdirs = [d for d in nested.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if len(nested_subdirs) >= 2:
            return nested
    return dataset_dir


def print_missing_dataset_instructions(dataset_dir: Path) -> None:
    """Print clear instructions when the PlantVillage dataset is not found."""
    print("\n" + "=" * 72)
    print("DATASET NOT FOUND")
    print("=" * 72)
    print(f"Expected PlantVillage class folders inside:\n  {dataset_dir}\n")
    print("How to set up the dataset:")
    print("1. Download the PlantVillage dataset from Kaggle:")
    print("   https://www.kaggle.com/datasets/emmarex/plantdisease")
    print("2. Extract the downloaded archive.")
    print(f"3. Place the class folders (e.g., Pepper__bell___Bacterial_spot,")
    print(f"   Tomato_Early_blight, Potato___healthy, etc.) inside:\n   {dataset_dir}")
    print("   (Or place the extracted 'PlantVillage' folder directly inside 'dataset/')")
    print("4. Re-run: python train_model.py")
    print("=" * 72 + "\n")


def collect_image_paths(dataset_dir: Path):
    """Scan class folders and collect (image_path, class_index) pairs."""
    resolved_dir = resolve_dataset_dir(dataset_dir)
    if not resolved_dir.exists():
        print_missing_dataset_instructions(dataset_dir)
        sys.exit(1)

    class_dirs = sorted(
        [d for d in resolved_dir.iterdir() if d.is_dir() and not d.name.startswith(".")],
        key=lambda p: p.name,
    )
    if len(class_dirs) < 2:
        print_missing_dataset_instructions(dataset_dir)
        sys.exit(1)

    class_names = []
    file_paths = []
    labels = []
    class_counts = {}

    for class_dir in class_dirs:
        images = [
            str(p)
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        ]
        if not images:
            continue
        idx = len(class_names)
        class_names.append(class_dir.name)
        class_counts[class_dir.name] = len(images)
        file_paths.extend(images)
        labels.extend([idx] * len(images))

    if len(file_paths) == 0:
        print_missing_dataset_instructions(dataset_dir)
        sys.exit(1)

    return np.array(file_paths), np.array(labels), class_names, class_counts, resolved_dir


def save_dataset_statistics(class_counts: dict, resolved_dir: Path) -> None:
    """Save dataset distribution chart and print summary statistics."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    total = sum(class_counts.values())
    print(f"\nDataset Directory : {resolved_dir}")
    print(f"Total Classes     : {len(class_counts)}")
    print(f"Total Images      : {total}")
    print("-" * 50)
    for name, count in class_counts.items():
        print(f"  {name:<42} {count:>5}")

    # Plot class distribution
    fig, ax = plt.subplots(figsize=(12, max(5, len(class_counts) * 0.32)))
    names = list(class_counts.keys())
    counts = list(class_counts.values())
    y_pos = np.arange(len(names))
    ax.barh(y_pos, counts, color="#2e7d32", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Images")
    ax.set_title("PlantVillage Dataset Class Distribution")
    plt.tight_layout()
    fig.savefig(EVAL_DIR / "dataset_distribution.png", dpi=150)
    plt.close(fig)


def decode_and_preprocess(file_path, label):
    """Load image, resize to 224x224, and normalize pixel values to [0, 1]."""
    img_bytes = tf.io.read_file(file_path)
    img = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    img.set_shape([IMG_SIZE[0], IMG_SIZE[1], 3])
    return img, label


def build_datasets(
    file_paths: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    seed: int = 42,
):
    """
    Create stratified train (70%), validation (15%), and test (15%) tf.data.Datasets
    with zero data leakage.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        file_paths, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    print(f"\nStratified Split -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )

    def make_ds(paths, lbls, training=False):
        ds = tf.data.Dataset.from_tensor_slices((paths, lbls))
        if training:
            ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=seed)
        ds = ds.map(decode_and_preprocess, num_parallel_calls=AUTOTUNE)
        if training:
            ds = ds.map(
                lambda x, y: (tf.clip_by_value(data_augmentation(x, training=True), 0.0, 1.0), y),
                num_parallel_calls=AUTOTUNE,
            )
        ds = ds.batch(batch_size).prefetch(AUTOTUNE)
        return ds

    train_ds = make_ds(X_train, y_train, training=True)
    val_ds = make_ds(X_val, y_val, training=False)
    test_ds = make_ds(X_test, y_test, training=False)
    return train_ds, val_ds, test_ds, y_test


def build_baseline_cnn(num_classes: int) -> keras.Model:
    """Build a custom 4-block CNN baseline model."""
    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="last_conv")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="PlantDisease_Baseline_CNN")
    return model


def build_mobilenetv2(num_classes: int) -> keras.Model:
    """Build a MobileNetV2 transfer-learning model accepting [0, 1] inputs."""
    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    # Convert [0, 1] -> [-1, 1] expected by MobileNetV2
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(inputs)

    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="PlantDisease_MobileNetV2")
    return model


def plot_training_history(history, save_path: Path) -> None:
    """Save accuracy and loss curves for training and validation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(history.history["accuracy"], label="Train Accuracy", color="#2e7d32", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy", color="#66bb6a", linewidth=2)
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history["loss"], label="Train Loss", color="#c62828", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Val Loss", color="#ef5350", linewidth=2)
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: Path) -> None:
    """Save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.55), max(8, len(class_names) * 0.5)))
    sns.heatmap(
        cm,
        annot=len(class_names) <= 20,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Test Set Confusion Matrix")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    file_paths, labels, class_names, class_counts, resolved_dir = collect_image_paths(
        Path(args.dataset)
    )
    save_dataset_statistics(class_counts, resolved_dir)

    train_ds, val_ds, test_ds, y_test = build_datasets(
        file_paths, labels, batch_size=args.batch_size
    )

    num_classes = len(class_names)
    model_path = MODELS_DIR / "plant_disease_model.keras"
    class_names_path = MODELS_DIR / "class_names.json"

    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    epochs_completed = args.epochs
    if not args.eval_only:
        if args.model == "cnn":
            model = build_baseline_cnn(num_classes)
            lr = 1e-3
        else:
            model = build_mobilenetv2(num_classes)
            lr = 1e-3

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.summary()

        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.3,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        print(f"\nStarting training ({args.model}) for up to {args.epochs} epochs...")
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
        )
        epochs_completed = len(history.history["accuracy"])
        plot_training_history(history, EVAL_DIR / "training_curves.png")

    # Load best saved model for test evaluation
    best_model = keras.models.load_model(model_path)
    print("\nEvaluating best model on held-out Test set...")
    y_probs = best_model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_probs, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    report_text = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    plot_confusion_matrix(cm, class_names, EVAL_DIR / "confusion_matrix.png")

    with open(EVAL_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    metrics_payload = {
        "model_architecture": "MobileNetV2 Transfer Learning" if args.model == "mobilenetv2" else "Baseline CNN",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "num_classes": num_classes,
        "total_images": int(len(file_paths)),
        "test_samples": int(len(y_test)),
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "epochs_completed": epochs_completed,
        "class_distribution": class_counts,
        "classification_report": report_dict,
    }
    with open(MODELS_DIR / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n" + "=" * 60)
    print("TEST EVALUATION RESULTS")
    print("=" * 60)
    print(f"Accuracy  : {acc * 100:.2f}%")
    print(f"Precision : {prec * 100:.2f}%")
    print(f"Recall    : {rec * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print("\nClassification Report:\n")
    print(report_text)
    print(f"Best model saved to   : {model_path}")
    print(f"Class mapping saved to: {class_names_path}")
    print(f"Metrics saved to      : {MODELS_DIR / 'training_metrics.json'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Plant Disease Detection Model")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET_DIR),
        help="Path to PlantVillage dataset directory",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["mobilenetv2", "cnn"],
        default="mobilenetv2",
        help="Model architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing saved model without retraining")
    return parser.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
