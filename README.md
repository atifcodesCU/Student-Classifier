# Student Performance Classifier
**First-Semester B.Tech AI/ML Lab Project**

A clean, beginner-friendly supervised classification project that predicts student performance category (**Low / Medium / High**) from simple academic and lifestyle features.

---

## Project Folder Structure

```
student_performance_project/
│
├── student_performance.csv      # Synthetic dataset (500 students)
├── train_model.py               # Preprocessing + training + evaluation
├── app.py                       # Streamlit dashboard
├── requirements.txt             # Python packages
├── model_artifacts.joblib       # Created after running train_model.py
├── model_metrics.csv            # Created after running train_model.py
└── README.md                    # This file
```

---

## Exact Windows PowerShell Commands

Open PowerShell in the project folder and run these commands one by one.

### 1. Create a virtual environment (recommended)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install packages

```powershell
pip install -r requirements.txt
```

### 3. Train the models

```powershell
python train_model.py
```

This will:
- Load and clean the data
- Train Logistic Regression, Decision Tree, and KNN
- Print accuracy, precision, recall, F1 and confusion matrices
- Save `model_artifacts.joblib` and `model_metrics.csv`

### 4. Launch the Streamlit app

```powershell
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

---

## How to Test the Project

1. Run `train_model.py` and check that accuracy numbers appear and files are created.
2. Open the app → go to **Predict Performance**.
3. Move the sliders and click **Predict Performance**. You should see Low / Medium / High with a confidence chart.
4. Visit **Dataset & EDA** to see charts, correlation heatmap, and statistics.
5. Visit **Model Evaluation** to compare the three models.

---

## Common Errors & Fixes

| Error | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'sklearn'` | Run `pip install -r requirements.txt` again inside the activated venv |
| `FileNotFoundError: student_performance.csv` | Make sure you are inside the project folder when running the scripts |
| `Model not found` in the app | Run `python train_model.py` first |
| Streamlit page looks broken | Hard-refresh the browser (Ctrl+F5) or restart with `streamlit run app.py` |
| PowerShell execution policy error | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once |

---

## Dataset Notes (Important for Viva)

- The dataset is **synthetic**. It was created only for this lab demonstration.
- Performance labels (Low / Medium / High) were generated from a weighted combination of the five features plus random noise, then divided by quantiles so the three classes are roughly equal in size.
- A few missing values were intentionally added so you can practice simple median imputation.
- **Never claim** that the model proves real-world accuracy. Always state that it is a learning project on synthetic data.

---

## Features Used

| Feature | Description |
|---------|-------------|
| Attendance | Percentage of classes attended (40–100) |
| Previous_Score | Score in previous examination (20–100) |
| Study_Hours | Average daily study hours (0.5–12) |
| Practice_Papers | Number of sample question papers practised |
| Sleep_Hours | Average sleep hours per day (4–10) |

**Target:** Performance ∈ {Low, Medium, High}

---

## Models Compared

1. **Logistic Regression** – learns weights for each feature
2. **Decision Tree** – series of if-else questions (max depth 5)
3. **K-Nearest Neighbors** – majority vote of 5 closest students

The best model (by accuracy) is automatically selected and used in the app.

---

## Syllabus Coverage (Unit 1)

| Syllabus Experiment | Covered in this project |
|---------------------|-------------------------|
| Exp 1 – Data preprocessing, Pandas, NumPy, Matplotlib | Yes – loading, missing-value handling, descriptive stats, plots |
| Exp 2 – Exploratory Data Analysis | Yes – histograms, boxplots, correlation heatmap, class distribution |
| Exp 3 – Supervised learning & classifier models | Yes – train/test split, three classic classifiers |
| Exp 4 – Building classification models | Yes – full pipeline + evaluation metrics |

Azure / Generative AI / Vision topics are **not** required for this core project and are left as optional future learning.

---

## Quick Viva Points

- **Why classification?** Syllabus focuses on classifier models; categories Low/Medium/High are easy to interpret.
- **Why synthetic data?** Easy to control, no privacy issues, perfect for first-semester demonstration.
- **What is supervised learning?** We have labelled examples (features + correct Performance). The model learns the mapping.
- **Train vs Test?** Model is trained on 80% of data and evaluated on the remaining 20% it has never seen.
- **Limitations?** Synthetic data, few features, estimates only – not for real academic decisions.
