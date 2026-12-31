"""
Student Performance Classifier - Model Training Script
First-Semester B.Tech AI/ML Lab Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# -------------------------------------------------
# 1. Load data
# -------------------------------------------------
DATA_PATH = Path(__file__).parent / "student_performance.csv"
df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("STUDENT PERFORMANCE CLASSIFIER - TRAINING")
print("=" * 50)
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# -------------------------------------------------
# 2. Preprocessing (beginner-friendly)
# -------------------------------------------------
# Drop Student_ID (not useful for prediction)
df = df.drop(columns=["Student_ID"])

# Handle missing values: fill with median (simple & robust for numeric)
numeric_cols = ["Attendance", "Previous_Score", "Study_Hours", "Practice_Papers", "Sleep_Hours"]
for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"Filled missing values in {col} with median = {median_val:.2f}")

print("\nMissing values after cleaning:\n", df.isnull().sum())

# Features and target
feature_cols = ["Attendance", "Previous_Score", "Study_Hours", "Practice_Papers", "Sleep_Hours"]
X = df[feature_cols]
y = df["Performance"]

# Encode target labels: Low=0, Medium=1, High=2
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print(f"\nClass labels: {list(label_encoder.classes_)}")
print(f"Encoded mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

# Train-test split (80% train, 20% test) - standard practice
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")

# Scale features (important for Logistic Regression and KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------
# 3. Train three beginner models
# -------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5)
}

results = {}

print("\n" + "=" * 50)
print("MODEL TRAINING & EVALUATION")
print("=" * 50)

for name, model in models.items():
    # Train
    if name == "Decision Tree":
        model.fit(X_train, y_train)          # Tree does not need scaling
        y_pred = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        "model": model,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
        "y_pred": y_pred
    }

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

# -------------------------------------------------
# 4. Select best model (by accuracy, then F1)
# -------------------------------------------------
best_name = max(results, key=lambda k: (results[k]["accuracy"], results[k]["f1"]))
best_model = results[best_name]["model"]
print("\n" + "=" * 50)
print(f"BEST MODEL: {best_name}")
print(f"Accuracy: {results[best_name]['accuracy']:.4f}")
print("=" * 50)

# -------------------------------------------------
# 5. Save artifacts
# -------------------------------------------------
artifacts = {
    "model": best_model,
    "scaler": scaler,
    "label_encoder": label_encoder,
    "feature_cols": feature_cols,
    "model_name": best_name,
    "results_summary": {
        name: {
            "accuracy": res["accuracy"],
            "precision": res["precision"],
            "recall": res["recall"],
            "f1": res["f1"]
        }
        for name, res in results.items()
    }
}

joblib.dump(artifacts, Path(__file__).parent / "model_artifacts.joblib")
print("\nSaved: model_artifacts.joblib")

# Also save a simple metrics CSV for the app
metrics_df = pd.DataFrame([
    {
        "Model": name,
        "Accuracy": res["accuracy"],
        "Precision": res["precision"],
        "Recall": res["recall"],
        "F1-Score": res["f1"]
    }
    for name, res in results.items()
])
metrics_df.to_csv(Path(__file__).parent / "model_metrics.csv", index=False)
print("Saved: model_metrics.csv")

print("\nTraining complete. You can now run the Streamlit app.")
