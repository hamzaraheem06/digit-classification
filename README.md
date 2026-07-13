<div align="center">

```
░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
█▀▄ █ █▀▀ █ ▀█▀   █▀█ █▀▀ █▀▀ █▀█ █▀▀ █ █ █ ▀▀█ █▀▀ █▀█
█ █ █ █ █ █ ░█░   █▀▄ █▀▀ █░░ █ █ █ █ █ █ █ ░ █ █▀▀ █▀▄
▀▀░ ▀ ▀▀▀ ▀ ░▀░   ▀░▀ ▀▀▀ ▀▀▀ ▀▀▀ ▀▀▀ ▀░▀░▀ ▀▀░ ▀▀▀ ▀░▀
░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
   ┌─────────────────────────────────┐
   │   ▄▄▄                           │
   │  █▀ ▀█   D R A W . P R E D I C T│
   │  █▄▄▄█ ─────────────────────────│
   │  ▀▄  ▄                          │
   │   ▀▀                            │
   └─────────────────────────────────┘
```

**A retro pixel-art handwritten digit classifier**
_Draw a number (0–9) in the box. Then hit PREDICT._

[![Python](https://img.shields.io/badge/PYTHON-3.11-2196F3?style=for-the-badge&labelColor=000000)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FASTAPI-0.110-009688?style=for-the-badge&labelColor=000000)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/SCIKIT--LEARN-1.9-E0553F?style=for-the-badge&labelColor=000000)](https://scikit-learn.org/)
[![MNIST](https://img.shields.io/badge/DATASET-MNIST-6ABF4B?style=for-the-badge&labelColor=000000)](https://en.wikipedia.org/wiki/MNIST_database)

</div>

<br>

## **&nbsp;PROJECT FLOW**

```mermaid
flowchart LR
    A[["📦 Fetch MNIST Data"]] --> B[["🧩 Prepare 784-pixel Features"]]
    B --> C[["🧠 Train SVM Model"]]
    C --> D[["💾 Save Model"]]
    D --> E[["🚀 FastAPI Prediction API"]]
    E --> F[["🖊️ Draw Digit in Browser"]]
    F --> G[["🎯 Predict Digit"]]

    style A fill:#2196F3,color:#fff,stroke:#000,stroke-width:2px
    style B fill:#2196F3,color:#fff,stroke:#000,stroke-width:2px
    style C fill:#E0553F,color:#fff,stroke:#000,stroke-width:2px
    style D fill:#E0553F,color:#fff,stroke:#000,stroke-width:2px
    style E fill:#6ABF4B,color:#fff,stroke:#000,stroke-width:2px
    style F fill:#6ABF4B,color:#fff,stroke:#000,stroke-width:2px
    style G fill:#F5C518,color:#000,stroke:#000,stroke-width:2px
```

## **&nbsp;APPLICATION PREVIEW**

<div align="center">

![Application Preview](images/image-preview.png)

</div>

<br>

## **&nbsp;WHAT THE PROJECT DOES**

- Loads the MNIST handwritten digit dataset
- Converts each image into a flattened 784-feature vector
- Trains an SVM classifier with an RBF kernel
- Serves the model through a lightweight web app
- Lets users draw digits and receive predictions in real time

<br>

## **&nbsp;PERFORMANCE PLOTS**

<div align="center">

![Benchmark Plot](images/benchmark.png)

</div>

<br>

## **&nbsp;PROJECT FILES**

- [`train_model.py`](train_model.py) — trains and saves the model
- [`main.py`](main.py) — FastAPI backend for predictions
- [`index.html`](index.html) — retro frontend drawing interface
- [`digit_classification.ipynb`](digit_classification.ipynb) — notebook with data exploration and model testing
- [`svm_rbf_model.joblib`](svm_rbf_model.joblib) — trained model artifact
- [`requirements.txt`](requirements.txt) — Python dependencies

<br>

## **▶ &nbsp;HOW TO RUN**

```
┌──────────────────────────────────────────┐
│  STEP 0 :: CREATE VENV                   │
└──────────────────────────────────────────┘
```

```
┌──────────────────────────────────────────┐
│  STEP 1 :: INSTALL DEPENDENCIES          │
└──────────────────────────────────────────┘
```

```bash
pip install -r requirements.txt
```

```
┌──────────────────────────────────────────┐
│  STEP 2 :: TRAIN THE MODEL               │
└──────────────────────────────────────────┘
```

```bash
python train_model.py
```

```
┌──────────────────────────────────────────┐
│  STEP 3 :: START THE BACKEND             │
└──────────────────────────────────────────┘
```

```bash
uvicorn main:app --reload
```

```
┌──────────────────────────────────────────┐
│  STEP 4 :: OPEN THE APP                  │
└──────────────────────────────────────────┘
```

```text
http://127.0.0.1:8000/
```

<br>

## **&nbsp;INPUT FORMAT**

The frontend is designed to match the MNIST format:

- `28 x 28` grayscale canvas
- Flattened into `784` pixel values
- Pixel values are converted to the same style used during model training

<br>

## &nbsp;NOTES

This project was built as a small full-stack ML demo, with the notebook exploring several classifiers before settling on the SVM-based approach used in the app.
