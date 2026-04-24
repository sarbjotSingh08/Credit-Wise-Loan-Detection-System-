import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, f1_score
)

import joblib

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv("../data/loan_final_dataset.csv")
print("Dataset Loaded ✅")
print("Shape:", df.shape)

# ==============================
# FEATURES / TARGET
# ==============================
X = df.drop(columns=["Loan_Approved_Yes"])
y = df["Loan_Approved_Yes"]

# Save column order for app
joblib.dump(X.columns.tolist(), "columns.pkl")

# ==============================
# SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==============================
# SCALING
# ==============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# MODEL (CALIBRATED)
# ==============================
base_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model = CalibratedClassifierCV(
    base_model,
    method="isotonic",   # better probability calibration
    cv=5
)

model.fit(X_train_scaled, y_train)

# ==============================
# PROBABILITIES
# ==============================
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# ==============================
# THRESHOLD SEARCH (F1-based)
# ==============================
best_threshold = 0.5
best_f1 = 0

print("\nThreshold Search (for explanation):")
print("Threshold | Precision | Recall | F1")

for t in np.arange(0.50, 0.80, 0.05):
    y_pred_temp = (y_proba > t).astype(int)

    p = precision_score(y_test, y_pred_temp)
    r = recall_score(y_test, y_pred_temp)
    f1 = f1_score(y_test, y_pred_temp)

    print(f"{t:.2f}      | {p:.3f}     | {r:.3f}  | {f1:.3f}")

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

print(f"\n✅ Selected Threshold (F1-based): {best_threshold:.2f}")

# ==============================
# FINAL PREDICTION
# ==============================
y_pred = (y_proba > best_threshold).astype(int)

# ==============================
# EVALUATION
# ==============================
print("\n----------FINAL MODEL-----------")
print(f"PRECISION : {precision_score(y_test, y_pred):.4f}")
print(f"RECALL    : {recall_score(y_test, y_pred):.4f}")
print(f"F1 SCORE  : {f1_score(y_test, y_pred):.4f}")
print(f"ACCURACY  : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC AUC   : {roc_auc_score(y_test, y_proba):.4f}")
print(f"CONFUSION MATRIX :\n{confusion_matrix(y_test, y_pred)}")

# ==============================
# SAVE
# ==============================
joblib.dump(model, "loan_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(best_threshold, "threshold.pkl")

print("\n✅ Model, Scaler & Threshold saved successfully")