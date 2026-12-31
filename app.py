"""
Flask Backend for Automated Plant Disease Detection Using Deep Learning.

Provides web routes and JSON REST APIs for:
- Image upload & validation (JPG, JPEG, PNG, size limits, PIL integrity check)
- Real-time disease prediction & confidence scores
- Grad-CAM explainability heatmap generation
- Structured disease information & educational treatment guidance
- Prediction history & downloadable diagnostic report
- Model evaluation metrics & supported disease categories
"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_cors import CORS
from werkzeug.utils import secure_filename

from disease_info import get_disease_info, list_supported_diseases
from predict import (
    InvalidImageError,
    ModelNotTrainedError,
    is_model_available,
    load_model_and_classes,
    predict_disease,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
GRADCAM_FOLDER = BASE_DIR / "static" / "uploads" / "gradcam"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "training_metrics.json"
HISTORY_PATH = MODELS_DIR / "prediction_history.json"
EVAL_DIR = BASE_DIR / "static" / "images" / "evaluation"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

app = Flask(__name__)
CORS(app)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
GRADCAM_FOLDER.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Preload trained model once at worker startup for faster first inference
if is_model_available():
    try:
        load_model_and_classes()
    except Exception:
        pass


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_history():
    if not HISTORY_PATH.exists():
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history_entry(entry: dict) -> None:
    history = load_history()
    history.insert(0, entry)
    history = history[:30]  # keep latest 30 predictions
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def get_model_metrics():
    if not METRICS_PATH.exists():
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", model_ready=is_model_available())


@app.route("/detect")
def detection_page():
    return render_template("detection.html", model_ready=is_model_available())


@app.route("/results")
def results_page():
    return render_template("results.html", model_ready=is_model_available())


@app.route("/about")
def about_page():
    metrics = get_model_metrics()
    eval_plots = {
        "training_curves": (EVAL_DIR / "training_curves.png").exists(),
        "confusion_matrix": (EVAL_DIR / "confusion_matrix.png").exists(),
        "dataset_distribution": (EVAL_DIR / "dataset_distribution.png").exists(),
    }
    return render_template(
        "about.html",
        model_ready=is_model_available(),
        metrics=metrics,
        eval_plots=eval_plots,
    )


@app.route("/contact")
def contact_page():
    return render_template("contact.html", model_ready=is_model_available())


# ---------------------------------------------------------------------------
# REST API Routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({
        "status": "ok",
        "model_ready": is_model_available(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    metrics = get_model_metrics()
    classes = []
    if is_model_available():
        try:
            _, classes = load_model_and_classes()
        except Exception:
            classes = []
    return jsonify({
        "model_ready": is_model_available(),
        "metrics": metrics,
        "supported_classes": classes,
        "diseases": list_supported_diseases(classes if classes else None),
    })


@app.route("/api/diseases", methods=["GET"])
def api_diseases():
    classes = None
    if is_model_available():
        try:
            _, classes = load_model_and_classes()
        except Exception:
            classes = None
    return jsonify({"diseases": list_supported_diseases(classes)})


@app.route("/api/history", methods=["GET", "DELETE"])
def api_history():
    if request.method == "DELETE":
        if HISTORY_PATH.exists():
            HISTORY_PATH.unlink()
        return jsonify({"message": "Prediction history cleared.", "history": []})
    return jsonify({"history": load_history()})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not is_model_available():
        return jsonify({
            "error": "Model training is required before predictions can be made.",
            "code": "MODEL_NOT_TRAINED",
            "instructions": (
                "Download the PlantVillage dataset from Kaggle "
                "(https://www.kaggle.com/datasets/emmarex/plantdisease), place the class folders "
                "inside 'dataset/', and run 'python train_model.py'."
            ),
        }), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided in request field 'image'."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected. Please choose a JPG, JPEG, or PNG image."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Unsupported file format. Only JPG, JPEG, and PNG images are allowed."
        }), 400

    original_name = secure_filename(file.filename)
    unique_id = uuid.uuid4().hex[:10]
    ext = original_name.rsplit(".", 1)[1].lower()
    saved_filename = f"{unique_id}_{original_name}"
    saved_path = UPLOAD_FOLDER / saved_filename
    gradcam_path = GRADCAM_FOLDER / f"gradcam_{unique_id}.{ext if ext != 'jpg' else 'png'}"

    try:
        file.save(saved_path)
        raw_result = predict_disease(saved_path, gradcam_output_path=gradcam_path)
    except InvalidImageError as exc:
        if saved_path.exists():
            saved_path.unlink()
        return jsonify({"error": str(exc)}), 400
    except ModelNotTrainedError as exc:
        return jsonify({"error": str(exc), "code": "MODEL_NOT_TRAINED"}), 503
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    info = get_disease_info(raw_result["predicted_class"])
    top_preds_enriched = []
    for item in raw_result["top_predictions"]:
        d_info = get_disease_info(item["class_name"])
        top_preds_enriched.append({
            "class_name": item["class_name"],
            "plant": d_info["plant"],
            "disease": d_info["disease"],
            "confidence": item["confidence"],
        })

    image_url = url_for("static", filename=f"uploads/{saved_filename}")
    gradcam_url = (
        url_for("static", filename=f"uploads/gradcam/{raw_result['gradcam_filename']}")
        if raw_result.get("gradcam_filename")
        else None
    )

    response_payload = {
        "id": unique_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": original_name,
        "image_url": image_url,
        "gradcam_url": gradcam_url,
        "predicted_class": raw_result["predicted_class"],
        "plant": info["plant"],
        "disease": info["disease"],
        "status": info["status"],
        "is_healthy": info["is_healthy"],
        "confidence": raw_result["confidence"],
        "is_uncertain": raw_result["is_uncertain"],
        "warning_message": raw_result["warning_message"],
        "foliage_ratio": raw_result["foliage_ratio"],
        "top_predictions": top_preds_enriched,
        "symptoms": info["symptoms"],
        "causes": info["causes"],
        "prevention": info["prevention"],
        "treatment": info["treatment"],
    }

    save_history_entry({
        "id": unique_id,
        "timestamp": response_payload["timestamp"],
        "filename": original_name,
        "image_url": image_url,
        "plant": info["plant"],
        "disease": info["disease"],
        "status": info["status"],
        "confidence": raw_result["confidence"],
    })

    return jsonify(response_payload), 200


@app.route("/api/report", methods=["POST"])
def api_download_report():
    """Generate a clean downloadable text/markdown diagnostic report from prediction JSON."""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No prediction payload provided."}), 400

    lines = [
        "============================================================",
        "  AUTOMATED PLANT DISEASE DETECTION - DIAGNOSTIC REPORT",
        "============================================================",
        f"Report ID        : {data.get('id', 'N/A')}",
        f"Generated At     : {data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}",
        f"Image File       : {data.get('filename', 'N/A')}",
        "------------------------------------------------------------",
        f"Plant Identified : {data.get('plant', 'Unknown')}",
        f"Health Status    : {data.get('status', 'Unknown')}",
        f"Diagnosis        : {data.get('disease', 'Unknown')}",
        f"Confidence       : {data.get('confidence', 0)}%",
        "------------------------------------------------------------",
    ]
    if data.get("warning_message"):
        lines.extend(["WARNING:", f"  ! {data['warning_message']}", ""])

    for title, key in [
        ("OBSERVED SYMPTOMS", "symptoms"),
        ("POSSIBLE CAUSES", "causes"),
        ("PREVENTION METHODS", "prevention"),
        ("EDUCATIONAL TREATMENT GUIDANCE", "treatment"),
    ]:
        lines.append(f"{title}:")
        for item in data.get(key, []):
            lines.append(f"  - {item}")
        lines.append("")

    lines.extend([
        "------------------------------------------------------------",
        "Disclaimer: Treatment suggestions are general educational",
        "guidance and not a substitute for certified agronomic advice.",
        "============================================================",
    ])

    report_text = "\n".join(lines)
    return Response(
        report_text,
        mimetype="text/plain",
        headers={
            "Content-Disposition": f"attachment; filename=plant_report_{data.get('id', 'scan')}.txt"
        },
    )


@app.errorhandler(413)
def file_too_large(_e):
    return jsonify({
        "error": "File is too large. Maximum allowed image size is 10 MB."
    }), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
