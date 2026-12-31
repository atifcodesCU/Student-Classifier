"""
Student Performance Classifier - Streamlit Dashboard
First-Semester B.Tech AI/ML Lab Project
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="Student Performance Classifier",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2c5282 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .main-header p { margin: 0.4rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }
    .metric-card {
        background: #f7fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card h3 { margin: 0; font-size: 0.85rem; color: #64748b; font-weight: 500; }
    .metric-card p { margin: 0.3rem 0 0 0; font-size: 1.5rem; font-weight: 700; color: #1e293b; }
    .result-box { border-radius: 12px; padding: 1.5rem; text-align: center; margin: 1rem 0; }
    .result-low { background: #fef2f2; border: 2px solid #fca5a5; color: #991b1b; }
    .result-medium { background: #fffbeb; border: 2px solid #fcd34d; color: #92400e; }
    .result-high { background: #f0fdf4; border: 2px solid #86efac; color: #166534; }
    .section-title {
        font-size: 1.15rem; font-weight: 600; color: #1e293b;
        margin: 1.2rem 0 0.8rem 0; border-left: 4px solid #2c5282; padding-left: 0.7rem;
    }
    .info-box {
        background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 8px;
        padding: 0.9rem 1.1rem; font-size: 0.9rem; color: #0c4a6e; margin: 0.8rem 0;
    }
    .limit-box {
        background: #fefce8; border: 1px solid #fde047; border-radius: 8px;
        padding: 0.9rem 1.1rem; font-size: 0.9rem; color: #713f12; margin: 0.8rem 0;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load files
# -------------------------------------------------
@st.cache_resource
def load_artifacts():
    path = Path(__file__).parent / "model_artifacts.joblib"
    if not path.exists():
        return None
    return joblib.load(path)

@st.cache_data
def load_data():
    path = Path(__file__).parent / "student_performance.csv"
    return pd.read_csv(path)

@st.cache_data
def load_metrics():
    path = Path(__file__).parent / "model_metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

artifacts = load_artifacts()
df_raw = load_data()
metrics_df = load_metrics()

# History helpers
HISTORY_FILE = Path(__file__).parent / "prediction_history.csv"

def load_history():
    if HISTORY_FILE.exists():
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=[
        "DateTime", "Attendance", "Previous_Score", "Study_Hours",
        "Practice_Papers", "Sleep_Hours", "Predicted", "Marks_Range"
    ])

def save_to_history(row):
    history_df = load_history()
    history_df = pd.concat([history_df, pd.DataFrame([row])], ignore_index=True)
    history_df.to_csv(HISTORY_FILE, index=False)

# -------------------------------------------------
# Header
# -------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>Student Performance Classifier</h1>
    <p>Predict academic performance category (Low / Medium / High) using simple supervised learning models</p>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Predict Performance", "History", "Dataset & EDA", "Model Evaluation", "About the Project"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Features used**")
st.sidebar.markdown("""
- Attendance (%)
- Previous Score
- Study Hours / day
- Practice Papers
- Sleep Hours
""")
st.sidebar.markdown("---")
st.sidebar.caption("First-Semester B.Tech AI/ML Lab Project")

# =======================================================
# PAGE 1: PREDICT PERFORMANCE + HISTORY
# =======================================================
if page == "Predict Performance":
    st.markdown('<p class="section-title">Enter Student Details</p>', unsafe_allow_html=True)

    if artifacts is None:
        st.error("Model not found. Please run `py train_model.py` first.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            attendance = st.slider("Attendance (%)", 40.0, 100.0, 80.0, 0.5)
            previous_score = st.slider("Previous Exam Score", 20.0, 100.0, 65.0, 0.5)
            study_hours = st.slider("Study Hours per Day", 0.5, 12.0, 4.5, 0.1)

        with col2:
            practice_papers = st.slider("Practice Papers Solved", 0, 30, 8, 1)
            sleep_hours = st.slider("Average Sleep Hours", 4.0, 10.0, 7.0, 0.1)

        predict_btn = st.button("Predict Performance", type="primary", use_container_width=True)

        if predict_btn:
            feature_cols = artifacts["feature_cols"]
            input_data = pd.DataFrame([[
                attendance, previous_score, study_hours, practice_papers, sleep_hours
            ]], columns=feature_cols)

            model = artifacts["model"]
            scaler = artifacts["scaler"]
            le = artifacts["label_encoder"]
            model_name = artifacts["model_name"]

            if model_name != "Decision Tree":
                input_scaled = scaler.transform(input_data)
                pred_encoded = model.predict(input_scaled)[0]
                proba = model.predict_proba(input_scaled)[0] if hasattr(model, "predict_proba") else None
            else:
                pred_encoded = model.predict(input_data)[0]
                proba = model.predict_proba(input_data)[0] if hasattr(model, "predict_proba") else None

            pred_label = le.inverse_transform([pred_encoded])[0]

            marks_range = {
                "Low": ("Below 55", "≈ 40 – 54"),
                "Medium": ("55 – 74", "≈ 55 – 74"),
                "High": ("75 and above", "≈ 75 – 100")
            }
            range_text, score_text = marks_range.get(pred_label, ("—", "—"))

            if pred_label == "Low":
                css_class = "result-low"
                message = "The model predicts <b>Low</b> performance. Extra support and study planning may help."
            elif pred_label == "Medium":
                css_class = "result-medium"
                message = "The model predicts <b>Medium</b> performance. Consistent effort can push this higher."
            else:
                css_class = "result-high"
                message = "The model predicts <b>High</b> performance. Keep up the good habits!"

            st.markdown(f"""
            <div class="result-box {css_class}">
                <h2 style="margin:0; font-size:1.8rem;">{pred_label} Performance</h2>
                <p style="margin:0.6rem 0 0.2rem 0; font-size:1.15rem;">
                    Approximate Marks Range: <b>{range_text}</b>
                </p>
                <p style="margin:0.2rem 0 0 0; font-size:0.95rem; opacity:0.9;">
                    Estimated score band: {score_text}
                </p>
                <p style="margin:0.7rem 0 0 0;">{message}</p>
            </div>
            """, unsafe_allow_html=True)

            st.caption(f"Predicted by: **{model_name}**")

            # Save to history
            new_row = {
                "DateTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Attendance": attendance,
                "Previous_Score": previous_score,
                "Study_Hours": study_hours,
                "Practice_Papers": practice_papers,
                "Sleep_Hours": sleep_hours,
                "Predicted": pred_label,
                "Marks_Range": range_text
            }
            save_to_history(new_row)
            st.success("Prediction saved to history!")

            # Probability chart
            if proba is not None:
                st.markdown('<p class="section-title">Prediction Confidence</p>', unsafe_allow_html=True)
                proba_df = pd.DataFrame({
                    "Category": le.classes_,
                    "Probability": proba
                }).sort_values("Probability", ascending=False)

                fig, ax = plt.subplots(figsize=(6, 2.8))
                colors = ["#ef4444" if c == "Low" else "#f59e0b" if c == "Medium" else "#22c55e" for c in proba_df["Category"]]
                bars = ax.barh(proba_df["Category"], proba_df["Probability"], color=colors, height=0.55)
                ax.set_xlim(0, 1)
                ax.set_xlabel("Probability")
                for bar, val in zip(bars, proba_df["Probability"]):
                    ax.text(val + 0.02, bar.get_y() + bar.get_height()/2, f"{val:.1%}", va="center", fontsize=9)
                sns.despine(left=True, bottom=True)
                st.pyplot(fig)
                plt.close()

        st.markdown("""
        <div class="limit-box">
            <strong>Important:</strong> This is an estimate based on a synthetic educational dataset. 
            Use the prediction only as a learning demonstration, not for real academic decisions.
        </div>
        """, unsafe_allow_html=True)

    # History Section
    st.markdown("---")
    st.markdown('<p class="section-title">Prediction History</p>', unsafe_allow_html=True)
    history_df = load_history()

    if len(history_df) == 0:
        st.info("No predictions yet. Make a prediction to see history.")
    else:
        history_df = history_df.iloc[::-1].reset_index(drop=True)
        st.dataframe(history_df, use_container_width=True)
        if st.button("Clear History"):
            if HISTORY_FILE.exists():
                HISTORY_FILE.unlink()
            st.rerun()

# =======================================================
# PAGE 2: DATASET & EDA
# =======================================================

# =======================================================
# PAGE: HISTORY
# =======================================================
elif page == "History":
    st.markdown('<p class="section-title">Prediction History</p>', unsafe_allow_html=True)
    st.write("All previous predictions are saved here automatically.")

    history_df = load_history()

    if len(history_df) == 0:
        st.info("No predictions yet. Go to **Predict Performance** page and make a prediction.")
    else:
        # Show latest first
        history_df = history_df.iloc[::-1].reset_index(drop=True)

        st.metric("Total Predictions", len(history_df))
        st.dataframe(history_df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear All History", type="secondary"):
                if HISTORY_FILE.exists():
                    HISTORY_FILE.unlink()
                st.success("History cleared!")
                st.rerun()
        with col2:
            csv = history_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download History as CSV",
                data=csv,
                file_name="prediction_history.csv",
                mime="text/csv"
            )


elif page == "Dataset & EDA":
    st.markdown('<p class="section-title">Dataset Overview</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <strong>Dataset Disclosure:</strong> This dataset is used for academic demonstration. 
        Performance labels (Low / Medium / High) are derived from the features.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><h3>Total Students</h3><p>{len(df_raw)}</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h3>Features</h3><p>5</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h3>Classes</h3><p>3</p></div>', unsafe_allow_html=True)
    with col4:
        missing = int(df_raw.isnull().sum().sum())
        st.markdown(f'<div class="metric-card"><h3>Missing Values</h3><p>{missing}</p></div>', unsafe_allow_html=True)

    st.markdown('<p class="section-title">Sample Data</p>', unsafe_allow_html=True)
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.markdown('<p class="section-title">Class Distribution</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(5, 3))
    counts = df_raw["Performance"].value_counts().reindex(["Low", "Medium", "High"])
    colors = ["#ef4444", "#f59e0b", "#22c55e"]
    ax.bar(counts.index, counts.values, color=colors, width=0.55)
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha="center", fontsize=10)
    sns.despine()
    st.pyplot(fig)
    plt.close()

    st.markdown('<p class="section-title">Descriptive Statistics</p>', unsafe_allow_html=True)
    st.dataframe(df_raw.describe().round(2), use_container_width=True)

    st.markdown('<p class="section-title">Feature Distributions</p>', unsafe_allow_html=True)
    numeric_cols = ["Attendance", "Previous_Score", "Study_Hours", "Practice_Papers", "Sleep_Hours"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        axes[i].hist(df_raw[col].dropna(), bins=20, color="#2c5282", edgecolor="white", alpha=0.85)
        axes[i].set_title(col, fontsize=10)
    axes[-1].axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown('<p class="section-title">Correlation Heatmap</p>', unsafe_allow_html=True)
    corr = df_raw[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax, square=True)
    st.pyplot(fig)
    plt.close()

# =======================================================
# PAGE 3: MODEL EVALUATION
# =======================================================
elif page == "Model Evaluation":
    st.markdown('<p class="section-title">Model Comparison</p>', unsafe_allow_html=True)

    if metrics_df is not None and artifacts is not None:
        st.dataframe(metrics_df, use_container_width=True)
        best = artifacts["model_name"]
        st.success(f"Selected model for the app: **{best}**")

        st.markdown('<p class="section-title">What do these metrics mean?</p>', unsafe_allow_html=True)
        st.markdown("""
        - **Accuracy**: Overall percentage of correct predictions  
        - **Precision**: Of all students predicted as a class, how many were actually correct  
        - **Recall**: Of all actual students of a class, how many the model found  
        - **F1-Score**: Balance between Precision and Recall  
        """)

        st.markdown('<p class="section-title">How the models work</p>', unsafe_allow_html=True)
        st.markdown("""
        | Model | Simple Idea |
        |-------|-------------|
        | **Logistic Regression** | Learns a weighted score from features and converts it into probabilities |
        | **Decision Tree** | Asks a series of yes/no questions (like a flowchart) |
        | **K-Nearest Neighbors** | Looks at the most similar students and takes majority vote |
        """)
    else:
        st.warning("Run `py train_model.py` first to generate evaluation metrics.")

# =======================================================
# PAGE 4: ABOUT THE PROJECT
# =======================================================
else:
    st.markdown('<p class="section-title">Project Abstract</p>', unsafe_allow_html=True)
    st.markdown("""
    This project builds a beginner-friendly **supervised classification system** that predicts a student's 
    academic performance category (Low, Medium, or High) from five simple features.
    """)

    st.markdown('<p class="section-title">Objectives</p>', unsafe_allow_html=True)
    st.markdown("""
    1. Perform data preprocessing  
    2. Conduct exploratory data analysis  
    3. Train and compare three classification models  
    4. Build an interactive Streamlit application  
    5. Clearly document limitations  
    """)

    st.markdown('<p class="section-title">Dataset</p>', unsafe_allow_html=True)
    st.markdown(f"""
    - Total Students: **{len(df_raw)}**  
    - Features: Attendance, Previous Score, Study Hours, Practice Papers, Sleep Hours  
    - Target: Performance (Low / Medium / High)  
    """)

    st.markdown('<p class="section-title">Final Model</p>', unsafe_allow_html=True)
    if artifacts:
        st.write(f"**{artifacts['model_name']}** (selected based on highest accuracy)")
    st.write("Training-Testing Ratio: **80% : 20%**")

    st.markdown('<p class="section-title">Limitations</p>', unsafe_allow_html=True)
    st.markdown("""
    - Dataset is used for academic demonstration  
    - Only five features are used  
    - Predictions are estimates only  
    - Not meant for real academic decisions  
    """)

st.markdown("---")
st.caption("Student Performance Classifier · First-Semester B.Tech AI/ML Lab · Built with Streamlit + scikit-learn")
