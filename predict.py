"""
Inference, Leaf Validation, and Grad-CAM Explainability Module.

Supports:
- Full TensorFlow/Keras (.keras) with Grad-CAM when TensorFlow is installed
- Lightweight LiteRT / TFLite (.tflite) for low-memory cloud hosting (e.g. Render 512MB Free Tier)
Uses the exact same preprocessing (224x224 resize, [0, 1] float32 normalization) as train_model.py.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
except ImportError:
    LiteRTInterpreter = None

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    tf = None
    keras = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
TFLITE_MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.tflite"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
IMG_SIZE = (224, 224)

# Confidence below this threshold triggers a non-leaf / uncertain prediction warning
CONFIDENCE_WARNING_THRESHOLD = 60.0


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is requested before a trained model exists."""


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be decoded as a valid RGB image."""


_cached_model: Optional[Any] = None
_cached_backend: Optional[str] = None
_cached_classes: Optional[List[str]] = None
_cached_grad_model: Optional[Any] = None


def is_model_available() -> bool:
    """Return True if class mapping and at least one trained model artifact exist."""
    has_model = (
        (LiteRTInterpreter is not None and TFLITE_MODEL_PATH.exists())
        or (tf is not None and MODEL_PATH.exists())
        or (tf is not None and TFLITE_MODEL_PATH.exists())
    )
    return CLASS_NAMES_PATH.exists() and has_model


def load_model_and_classes() -> Tuple[Any, List[str]]:
    """Load and cache the trained model, class names, and warmup inference."""
    global _cached_model, _cached_backend, _cached_classes

    if not is_model_available():
        raise ModelNotTrainedError(
            "Trained model not found. Please place the PlantVillage dataset in 'dataset/' "
            "and run 'python train_model.py' before making predictions."
        )

    if _cached_model is None:
        if LiteRTInterpreter is not None and TFLITE_MODEL_PATH.exists():
            interp = LiteRTInterpreter(model_path=str(TFLITE_MODEL_PATH))
            interp.allocate_tensors()
            _cached_model = interp
            _cached_backend = "tflite"
        elif keras is not None and MODEL_PATH.exists():
            _cached_model = keras.models.load_model(MODEL_PATH, compile=False)
            _cached_model(tf.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=tf.float32), training=False)
            _cached_backend = "keras"
        elif tf is not None and TFLITE_MODEL_PATH.exists():
            interp = tf.lite.Interpreter(model_path=str(TFLITE_MODEL_PATH))
            interp.allocate_tensors()
            _cached_model = interp
            _cached_backend = "tflite"

    if _cached_classes is None:
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            _cached_classes = json.load(f)

    return _cached_model, _cached_classes


def preprocess_image(image_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validate and preprocess an image identically to training.
    Returns:
        batch_tensor: shape (1, 224, 224, 3), float32 in [0, 1]
        rgb_uint8: shape (224, 224, 3), uint8 for Grad-CAM overlay
    """
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
            rgb_uint8 = np.array(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Uploaded file is not a valid image: {exc}") from exc

    norm_array = rgb_uint8.astype(np.float32) / 255.0
    batch_tensor = np.expand_dims(norm_array, axis=0)
    return batch_tensor, rgb_uint8


def compute_leaf_color_ratio(rgb_uint8: np.ndarray) -> float:
    """
    Heuristic check for plant-like foliage hues (green/yellow-green/brown-spotted leaf)
    to warn users if they upload unrelated images (e.g., faces, screenshots, documents).
    """
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    lower_foliage = np.array([15, 25, 25], dtype=np.uint8)
    upper_foliage = np.array([95, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_foliage, upper_foliage)
    return float(np.count_nonzero(mask)) / float(mask.size)


def generate_gradcam(
    model: Any,
    batch_tensor: np.ndarray,
    rgb_uint8: np.ndarray,
    pred_index: int,
    output_path: Path,
) -> Optional[str]:
    """
    Generate a Grad-CAM heatmap overlay when running the full Keras backend.
    """
    if tf is None or keras is None or _cached_backend != "keras":
        return None

    global _cached_grad_model
    try:
        target_layer = None
        nested_model = None
        for layer in model.layers:
            if isinstance(layer, keras.Model):
                nested_model = layer
                break
            if isinstance(layer, keras.layers.Conv2D):
                target_layer = layer

        if nested_model is not None:
            if _cached_grad_model is None:
                last_conv = None
                for sub in nested_model.layers:
                    if isinstance(sub, keras.layers.Conv2D):
                        last_conv = sub
                if last_conv is None:
                    return None
                _cached_grad_model = keras.Model(
                    inputs=nested_model.inputs,
                    outputs=[last_conv.output, nested_model.output],
                )
            backbone_grad_model = _cached_grad_model
            with tf.GradientTape() as tape:
                x = tf.cast(batch_tensor, tf.float32)
                conv_outputs = None
                for layer in model.layers:
                    if isinstance(layer, keras.layers.InputLayer):
                        continue
                    if layer is nested_model:
                        conv_outputs, x = backbone_grad_model(x, training=False)
                        tape.watch(conv_outputs)
                    else:
                        x = layer(x, training=False)
                loss = x[:, pred_index]
        elif target_layer is not None:
            if _cached_grad_model is None:
                _cached_grad_model = keras.Model(
                    inputs=model.inputs,
                    outputs=[target_layer.output, model.output],
                )
            with tf.GradientTape() as tape:
                conv_outputs, preds = _cached_grad_model(tf.cast(batch_tensor, tf.float32), training=False)
                loss = preds[:, pred_index]
        else:
            return None

        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = np.uint8(0.6 * rgb_uint8 + 0.4 * heatmap_color)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(output_path)
        return output_path.name
    except Exception:
        return None


def predict_disease(image_path: Path, gradcam_output_path: Optional[Path] = None) -> Dict:
    """Run disease prediction on an uploaded image and return structured results."""
    model, class_names = load_model_and_classes()
    batch_tensor, rgb_uint8 = preprocess_image(image_path)

    if _cached_backend == "tflite":
        in_det = model.get_input_details()[0]
        out_det = model.get_output_details()[0]
        model.set_tensor(in_det["index"], batch_tensor.astype(np.float32))
        model.invoke()
        probs = model.get_tensor(out_det["index"])[0]
    else:
        probs = model(tf.cast(batch_tensor, tf.float32), training=False).numpy()[0]

    top_indices = np.argsort(probs)[::-1][:3]
    best_idx = int(top_indices[0])
    best_class = class_names[best_idx]
    confidence = round(float(probs[best_idx]) * 100.0, 2)

    foliage_ratio = compute_leaf_color_ratio(rgb_uint8)
    is_uncertain = confidence < CONFIDENCE_WARNING_THRESHOLD or foliage_ratio < 0.08
    warning_message = None
    if foliage_ratio < 0.08:
        warning_message = (
            "The uploaded image does not appear to contain a clear plant leaf "
            "(very low foliage color presence). Please upload a close-up photo of a plant leaf."
        )
    elif confidence < CONFIDENCE_WARNING_THRESHOLD:
        warning_message = (
            f"Low prediction confidence ({confidence:.1f}%). The image may be blurry, poorly lit, "
            "or outside the supported PlantVillage crop categories."
        )

    top_predictions = [
        {"class_name": class_names[int(i)], "confidence": round(float(probs[int(i)]) * 100.0, 2)}
        for i in top_indices
    ]

    gradcam_filename = None
    enable_gradcam = os.environ.get("ENABLE_GRADCAM", "true").lower() == "true"
    if gradcam_output_path is not None and enable_gradcam:
        gradcam_filename = generate_gradcam(
            model, batch_tensor, rgb_uint8, best_idx, gradcam_output_path
        )

    return {
        "predicted_class": best_class,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "is_uncertain": is_uncertain,
        "warning_message": warning_message,
        "foliage_ratio": round(foliage_ratio * 100.0, 1),
        "gradcam_filename": gradcam_filename,
    }
