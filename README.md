# Medical Diagnosis Prediction

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![Category](https://img.shields.io/badge/Category-Healthcare%20ML%20/%20Classification-brightgreen.svg)]()

This repository contains the complete implementation and artifacts for the **Medical Diagnosis Prediction** project. 

## 📖 Overview
A clinical decision support model using Random Forests to predict diabetes and heart disease risk based on physiological markers.

---

## 🔍 Problem Statement & Objectives
* **Problem Statement:** Late diagnosis of chronic diseases increases patient risk and healthcare costs. Automated screening tools help identify high-risk patients.
* **Objective:** Build a high-precision binary classifier using patient physiological metrics to screen for diabetes.

---

## 🛠 Tech Stack & Methodology
* **Dataset Used:** Pima Indians Diabetes Database (Kaggle).
* **Primary Technologies:** Python, Pandas, Scikit-learn, Random Forest, Seaborn, Streamlit.
* **Key Methods:** Missing values imputation (median), recursive feature elimination (RFE), Random Forest classifier tuning, threshold adjustment for sensitivity.

---

## 📈 Results Summary
Achieved a Sensitivity (Recall) of 91% for screening diabetes, reducing false negatives and ensuring high screening coverage.

---

## 📂 Repository Structure
```text
medical-diagnosis-random-forest/
├── data/                  # Raw and preprocessed dataset folders (gitignored)
├── docs/                  # Project documentations and specifications
├── images/                # Visualization charts, dashboards, and schematics
├── models/                # Trained serialization model files (.pkl, .h5, etc.)
├── notebooks/             # Step-by-step Jupyter development notebooks
│   └── medical-diagnosis-random-forest_development.ipynb
├── src/                   # Production-ready Python source code scripts
│   └── src/train.py
├── .gitignore             # Standard Python ignore file
├── LICENSE                # MIT Open-source license
├── README.md              # Detailed repository handbook
└── requirements.txt       # Environment dependencies list
```

---

## 🚀 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mennaelzayat/medical-diagnosis-random-forest.git
   cd medical-diagnosis-random-forest
   ```

2. **Set up virtual environment & install requirements:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the model training or dashboard:**
   ```bash
   python src/train.py
   ```

---

## 🎓 Author & Contact
* **Name:** Menna Elzayat
* **Graduation:** June 2026 (IT Graduate, Tanta University)
* **LinkedIn:** [menna-elzayat](https://linkedin.com/in/menna-elzayat-686916272)
* **GitHub:** [mennaelzayat](https://github.com/mennaelzayat)
