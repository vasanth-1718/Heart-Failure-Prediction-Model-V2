# ==========================================
# FINAL HEART FAILURE ML PIPELINE (ULTIMATE)
# ==========================================

import pandas as pd

# Sklearn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# SMOTE
from imblearn.over_sampling import SMOTE

# XGBoost
from xgboost import XGBClassifier


# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_csv("data/augmented_data.csv")

X = df.drop("DEATH_EVENT", axis=1)
y = df["DEATH_EVENT"]


# -------------------------------
# 2. TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -------------------------------
# 3. SMOTE (BALANCE DATA)
# -------------------------------
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)


# -------------------------------
# 4. SCALING
# -------------------------------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)


# -------------------------------
# 5. XGBOOST MODEL (TUNED)
# -------------------------------
model = XGBClassifier(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.9,
    colsample_bytree=0.9,
    gamma=0.1,
    scale_pos_weight=2,   # helps minority class
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train_scaled, y_train_res)


# -------------------------------
# 6. THRESHOLD TUNING (KEY STEP)
# -------------------------------
y_prob = model.predict_proba(X_test_scaled)[:, 1]

threshold = 0.4   # change this (0.3–0.5) to experiment

y_pred = (y_prob > threshold).astype(int)


# -------------------------------
# 7. TEST RESULTS
# -------------------------------
print("\n========== TEST RESULTS ==========")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -------------------------------
# 8. CROSS VALIDATION
# -------------------------------
scores = cross_val_score(
    model,
    X_train_scaled,
    y_train_res,
    cv=5,
    scoring='accuracy'
)

print("\n========== CROSS VALIDATION ==========")
print("Fold Scores:", scores)
print("Mean Accuracy:", scores.mean())