# Automated Plant Disease Detection Using Deep Learning

An end-to-end **Computer Vision & Deep Learning** web application built with **TensorFlow/Keras**, **Python Flask**, **Grad-CAM**, and **HTML/CSS/JavaScript** for real-time plant leaf disease diagnosis, visual explainability, and educational agronomic guidance.

---

## Key Features

- **Plant & Disease Identification:** Classifies plant species, disease name, and Healthy/Diseased status from leaf images.
- **Deep Learning Models:** Supports both a **4-block Baseline CNN** and **MobileNetV2 Transfer Learning** (`224 × 224` RGB input, `[0, 1]` normalization).
- **Zero Data Leakage Pipeline:** Stratified Train (70%) / Validation (15%) / Test (15%) splitting with training-only data augmentation (flips, rotation, zoom, contrast).
- **Grad-CAM Visual Explainability:** Highlights the exact regions of the leaf that influenced the model's prediction.
- **Non-Leaf / Low-Confidence Guard:** Warns users when an uploaded image has low foliage presence or low prediction confidence instead of making overconfident guesses.
- **Structured Disease Knowledge Base:** Provides symptoms, possible causes, prevention methods, and general educational treatment recommendations.
- **Interactive Agricultural AI Dashboard:** Drag-and-drop upload, image preview, confidence distribution bars, prediction history, supported categories explorer, and downloadable diagnostic report (`.txt`).

---

## Dataset Source

- **PlantVillage Dataset (Kaggle):** [https://www.kaggle.com/datasets/emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease)
- Format: JPG / JPEG / PNG leaf images organized in class folders (e.g., `Tomato_Early_blight`, `Potato___Late_blight`, `Pepper__bell___healthy`).

---

## Project Structure

```text
plant-disease-detection/
├── app.py                        # Flask backend & REST APIs
├── train_model.py                # Dataset preprocessing, CNN/MobileNetV2 training & evaluation
├── predict.py                    # Inference, leaf validation & Grad-CAM heatmap generation
├── disease_info.py               # Structured plant disease knowledge base
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation & Windows setup guide
├── dataset/                      # Place extracted PlantVillage class folders here
├── models/                       # Saved model (.keras), class_names.json & training_metrics.json
├── notebooks/
│   └── plant_disease_analysis.ipynb
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── images/evaluation/        # Confusion matrix, training curves & dataset distribution plots
│   └── uploads/                  # Uploaded images & Grad-CAM overlays
└── templates/
    ├── base.html
    ├── index.html
    ├── detection.html
    ├── results.html
    ├── about.html
    └── contact.html
```

---

## Installation & Setup (Windows / VS Code)

1. **Open the project folder in VS Code:**
   ```powershell
   cd C:\Users\PAVAN\.gemini\antigravity\scratch\plant-disease-detection
   code .
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## Dataset Setup Instructions

1. Download the **PlantVillage** dataset from Kaggle:
   [https://www.kaggle.com/datasets/emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease)
2. Extract the downloaded ZIP archive.
3. Copy the extracted `PlantVillage` folder (or all class folders directly) into `dataset/`:
   ```text
   plant-disease-detection/dataset/PlantVillage/Tomato_Early_blight/...
   ```
   *(Both `dataset/<class_name>/` and `dataset/PlantVillage/<class_name>/` are automatically detected.)*

---

## Model Training Instructions

Train the **MobileNetV2 Transfer Learning** model (recommended):
```powershell
python train_model.py --model mobilenetv2 --epochs 15 --batch-size 32
```

Or train the **Baseline CNN** model:
```powershell
python train_model.py --model cnn --epochs 20 --batch-size 32
```

This will automatically:
- Generate `static/images/evaluation/dataset_distribution.png`
- Train with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`
- Evaluate on the held-out Test set (Accuracy, Precision, Recall, F1-score, Confusion Matrix, Classification Report)
- Save the best model to `models/plant_disease_model.keras`, class mapping to `models/class_names.json`, and metrics to `models/training_metrics.json`.

---

## Running the Web Application

1. Start the Flask server:
   ```powershell
   python app.py
   ```
2. Open your browser and navigate to:
   ```text
   http://127.0.0.1:5000
   ```

---

## Technologies Used

- **Deep Learning:** TensorFlow, Keras, MobileNetV2, Custom CNN, Grad-CAM
- **Data & Evaluation:** NumPy, Pandas, Scikit-Learn, Matplotlib, Seaborn, OpenCV, Pillow
- **Backend:** Python, Flask, Flask-CORS, Werkzeug
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Fetch API)

---

> **Disclaimer:** Treatment recommendations provided by this application are general educational guidance for academic demonstration and precision-agriculture learning, not a substitute for certified agronomic advice.
