# ❤️ Heart Failure Risk Prediction Dashboard

An end-to-end Machine Learning project that predicts the risk of heart failure using clinical patient data and presents results through an interactive Streamlit dashboard.

---

## 🚀 Live Features

* 🔍 Predict patient survival risk
* 📊 Risk score with visual indicator
* ⚠️ Risk categorization (Low / Moderate / High)
* 🧠 Intelligent insights based on input data
* 💻 Clean and user-friendly dashboard

---

## 🧠 Problem Statement

Heart failure is a critical medical condition where early risk prediction can save lives.

This project uses machine learning to:

* Analyze clinical parameters
* Predict mortality risk
* Assist in decision-making

---

## 📂 Dataset

* Heart Failure Clinical Records Dataset
* 299 patient records
* 12 clinical features

---

## ⚙️ Tech Stack

* Python
* pandas, numpy
* scikit-learn
* imbalanced-learn (SMOTE)
* XGBoost
* Streamlit

---

## 🔬 ML Pipeline

1. Data Loading
2. Train-Test Split
3. SMOTE (Handling Imbalanced Data)
4. Feature Scaling (StandardScaler)
5. Model Training (XGBoost)
6. Prediction + Probability Output
7. Threshold Tuning
8. Cross Validation

---

## 📊 Model Performance

| Metric             | Value |
| ------------------ | ----- |
| Accuracy           | ~85%  |
| Cross-Validation   | ~88%  |
| Recall (High Risk) | ~0.74 |

> Note: Model is optimized for realistic performance, avoiding data leakage.

---

## 🧠 Key Features

* Handles imbalanced data using SMOTE
* Uses XGBoost for strong predictive performance
* Includes threshold tuning for better recall
* Provides explainable insights for users

---

## 🖥️ Dashboard Usage

1. Enter patient details
2. Click **"Predict Risk"**
3. View:

   * Risk Score
   * Risk Level
   * Clinical Insights

---

## 🚀 Installation

```bash
git clone https://github.com/your-username/heart-failure-ai.git
cd heart-failure-ai
```

### Create environment (Python 3.11)

```bash
python3.11 -m venv venv311
source venv311/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run App

```bash
python -m streamlit run app.py
```

---

## 📁 Project Structure

```
heart_failure_ai/
│
├── data/
│   └── heart_failure_clinical_records_dataset.csv
│
├── app.py
├── requirements.txt
├── README.md
```

---

## 📌 Future Improvements

* Add feature importance visualization
* Deploy to cloud (Streamlit / AWS)
* Add real-time data input (API integration)
* Improve model with ensemble techniques

---

## 🙌 Author

**Vasanth Kumar**

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!
