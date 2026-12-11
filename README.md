# 🩺 CanScan — The Cancer Detection System

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.1-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36.0-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Live Demo](https://img.shields.io/badge/Live%20Demo-Deployed-success)

An end-to-end deep learning web application that analyzes dermatoscopic skin lesion images to detect potential malignancy, with **Grad-CAM** visual explainability to show *where* the model is looking.

### 🔗 Live Demo
**https://canscan.streamlit.app**

---

## 📌 Table of Contents
- [About the Project](#-about-the-project)
- [Problem Statement](#-problem-statement)
- [Solution & Key Features](#-solution--key-features)
- [How It Works](#-how-it-works)
- [Model Details](#-model-details)
- [Grad-CAM Explainability](#-grad-cam-explainability)
- [Repository Structure](#-repository-structure)
- [Tech Stack](#-tech-stack)
- [Installation & Local Setup](#-installation--local-setup)
- [Usage](#-usage)
- [Deployment](#-deployment)
- [Docker (FastAPI ML Service)](#-docker-fastapi-ml-service-optional)
- [Results](#-results)
- [Limitations & Disclaimer](#-limitations--disclaimer)
- [Future Scope](#-future-scope)
- [Contributing](#-contributing)
- [License](#-license)
- [Author](#-author)

---

## 📖 About the Project

**CanScan** is a skin cancer detection system built using transfer learning on DenseNet-121. Users upload a skin lesion image, and the system predicts whether the lesion is **Benign** or **Malignant / High-Risk**, along with a confidence score and a Grad-CAM heatmap overlay.

This was originally built as a FastAPI + Docker ML service (`ml/inference_api.py`) and later deployed as an interactive Streamlit web application for public use.

## 🎯 Problem Statement

Skin cancer, especially melanoma, is one of the most common cancers worldwide. Early detection significantly improves survival rates, but expert dermatologists are not always accessible. Automated screening tools can help in preliminary risk assessment, especially in remote areas.

## ✨ Solution & Key Features

- **AI-Based Prediction:** DenseNet-121 classifier fine-tuned for binary skin lesion classification
- **Grad-CAM Heatmap:** Visual explanation highlighting the region influencing the prediction
- **Calibrated Threshold:** Decision threshold of `0.44` optimized from evaluation results
- **Simple Web Interface:** Upload image → Get prediction + heatmap in seconds
- **Free Cloud Deployment:** Hosted live on Streamlit Community Cloud
- **Docker Support:** Original FastAPI inference service containerized with Docker

## ⚙️ How It Works

```
Uploaded Image (JPG/PNG)
        │
        ▼
Resize to 224 x 224
Convert to Float Array (1, 224, 224, 3)
        │
        ▼
DenseNet-121 Model Inference
        │
        ├──► Raw Probability P(Malignant)
        │
        ▼
Threshold = 0.44
├── P >= 0.44 → Malignant / High-Risk
└── P <  0.44 → Benign
        │
        ▼
Grad-CAM Heatmap Generation
Target Layer: conv5_block16_concat
        │
        ▼
Heatmap Overlay (0.6 Original + 0.4 Heatmap)
        │
        ▼
Result Displayed to User
```

### Prediction Logic

| Raw Probability | Prediction | Confidence |
|---|---|---|
| 0.289 | Benign | 71.1% |
| 0.812 | Malignant / High-Risk | 81.2% |
| >= 0.44 | Malignant / High-Risk | P × 100 |
| < 0.44 | Benign | (1 - P) × 100 |

## 🧠 Model Details

| Item | Details |
|---|---|
| Architecture | DenseNet-121 (Transfer Learning) |
| Framework | TensorFlow / Keras 2.15.1 |
| Input Size | 224 × 224 × 3 (RGB) |
| Output | Single sigmoid probability [0, 1] |
| Classes | Benign vs Malignant |
| Threshold | 0.44 |
| Model File | `models/skin_densenet121_weighted.h5` |
| Model Size | 27.58 MB |

Training, dataset preparation, and threshold selection scripts are available inside the `ml/` folder.

## 🔥 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) helps interpret the model:

1. Gradients of the malignant class score are computed with `tf.GradientTape`
2. Gradients flow into the last convolutional layer: `conv5_block16_concat`
3. Gradients are global-average-pooled to get channel weights
4. Weighted sum of feature maps produces a heatmap
5. ReLU is applied and the heatmap is normalized
6. Heatmap is resized, color-mapped with JET, and overlaid (60% image + 40% heatmap)

This shows doctors/users exactly which part of the lesion influenced the AI decision.

## 📁 Repository Structure

```
CanScan-The-Cancer-Detection-System-/
│
├── app.py                                  # Streamlit web app (Live deployment)
├── gradcam.py                              # Grad-CAM heatmap logic
├── requirements.txt                        # Streamlit app dependencies
├── README.md
│
├── models/
│   └── skin_densenet121_weighted.h5        # Trained model (27.58 MB)
│
├── ml/                                     # ML training & FastAPI service
│   ├── Dockerfile
│   ├── inference_api.py                    # FastAPI prediction API
│   ├── gradcam.py
│   ├── train.py
│   ├── prepare_dataset.py
│   ├── select_threshold.py
│   ├── investigate_model.py
│   ├── requirements.txt
│   └── models/
│       ├── evaluation_results.json
│       ├── training_history.json
│       ├── weighted_evaluation_results.json
│       └── weighted_training_history.json
│
├── backend/                                # Backend service modules
├── frontend/                               # Frontend modules
└── blockchain/                             # Blockchain integrity modules
```

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **Deep Learning:** TensorFlow 2.15.1, Keras
- **Architecture:** DenseNet-121
- **Computer Vision:** OpenCV, Pillow, NumPy
- **Web App:** Streamlit
- **API (Optional):** FastAPI, Uvicorn
- **Containerization:** Docker
- **Deployment:** Streamlit Community Cloud, GitHub

## 🚀 Installation & Local Setup

> **Note:** Python 3.11 is required. TensorFlow 2.15.1 does not work properly on Python 3.12+.

### 1. Clone the repository
```bash
git clone https://github.com/MrAyush07/CanScan-The-Cancer-Detection-System-.git
cd CanScan-The-Cancer-Detection-System-
```

### 2. Create and activate virtual environment
```bash
python -m venv .venv
```

Windows:
```powershell
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

`requirements.txt`:
```txt
tensorflow==2.15.1
numpy==1.26.4
Pillow
opencv-python-headless==4.11.0.86
streamlit==1.36.0
```

### 4. Run the app
```bash
python -m streamlit run app.py
```

Open in your browser:
```
http://localhost:8501
```

## 💻 Usage

1. Open the live app or run it locally
2. Click **Browse files** and upload a skin lesion image (JPG/JPEG/PNG)
3. Wait for analysis
4. View:
   - Uploaded Image
   - Grad-CAM Heatmap Overlay
   - Prediction: Benign / Malignant-High-Risk
   - Confidence %
   - Malignant Probability %

## ☁️ Deployment

This project is deployed free on **Streamlit Community Cloud**.

Deployment steps used:
1. Push `app.py`, `gradcam.py`, `requirements.txt`, and `models/skin_densenet121_weighted.h5` to GitHub root
2. Go to https://share.streamlit.io
3. Create New App → Select this repository → Branch `main` → Main file `app.py`
4. Advanced Settings → Python version **3.11**
5. Deploy

Live URL: https://canscan.streamlit.app

## 🐳 Docker (FastAPI ML Service) — Optional

The original ML API inside `ml/` can also be run with Docker:

```bash
docker build --progress=plain -t canscan-ml:local -f ml/Dockerfile ml
docker run --rm -p 8000:8000 --name canscan-ml canscan-ml:local
```

API Docs:
```
http://localhost:8000/docs
```

Endpoints:
- `GET /` — API status
- `GET /health` — Health check
- `POST /predict` — Upload image, get prediction + heatmap

## 📊 Results

The model was evaluated during training. Detailed metrics are saved in:

- `ml/models/evaluation_results.json`
- `ml/models/weighted_evaluation_results.json`
- `ml/models/training_history.json`
- `ml/models/weighted_training_history.json`

Example live outputs tested:
- Benign image → Probability `0.289` → **Benign**
- Malignant image → Probability `0.812` → **Malignant / High-Risk**
- Malignant image → Probability `0.710` → **Malignant / High-Risk (70.92%)**

## ⚠️ Limitations & Disclaimer

- This project is for **educational and portfolio purposes only**
- It is **NOT a medical device** and is not certified for clinical diagnosis
- Always consult a licensed dermatologist for medical advice
- Model performance depends on image quality and dataset diversity
- Do not use for skin tones / lesion types not represented in training data without validation

## 🔮 Future Scope

- Multi-class classification (full ISIC 7/8 classes)
- PDF report generation for patients/doctors
- User authentication and history tracking
- Integration with `backend/`, `frontend/`, and `blockchain/` modules for secure medical records
- Model optimization with ONNX / TFLite for faster, lighter inference
- Larger, more diverse dataset training

## 🤝 Contributing

Contributions are welcome. Please open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push and open a Pull Request

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

**Ayush Yadav**  
GitHub: [@MrAyush07](https://github.com/MrAyush07)  
Live Project: https://canscan.streamlit.app

---

⭐ If you found this project useful, please give it a star on GitHub!