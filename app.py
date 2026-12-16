"""Streamlit frontend for the Student Exam Score Predictor (Linear Regression)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import clean_raw_dataframe, engineer_features

MODEL_BUNDLE_PATH = PROJECT_ROOT / "Model" / "student_score_pipeline.joblib"
SCREENSHOT_DIR = PROJECT_ROOT / "Screenshots"

st.set_page_config(
    page_title="Student Score Predictor | Linear Regression",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .score-card {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.22);
    }
    .score-value {
        font-size: 3.1rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0.35rem 0;
    }
    .score-sub {
        font-size: 0.95rem;
        opacity: 0.9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle() -> dict:
    if not MODEL_BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {MODEL_BUNDLE_PATH}. Run the notebook first."
        )
    return joblib.load(MODEL_BUNDLE_PATH)


def score_band(score: float) -> tuple[str, str]:
    if score >= 85:
        return "Distinction (A+)", "#16a34a"
    if score >= 70:
        return "First Class (A)", "#2563eb"
    if score >= 55:
        return "Second Class (B)", "#d97706"
    if score >= 40:
        return "Pass (C)", "#ea580c"
    return "Needs Support (Below Pass)", "#dc2626"


def format_label(col_name: str) -> str:
    return col_name.replace("_", " ").replace("Pct", "(%)")


def predict_from_raw(raw_df: pd.DataFrame, bundle: dict) -> np.ndarray:
    cleaned = clean_raw_dataframe(raw_df, target_col=None)
    engineered = engineer_features(cleaned)
    preds = bundle["pipeline"].predict(engineered)
    return np.clip(preds, 0.0, 100.0)


def main() -> None:
    bundle = load_model_bundle()
    test_metrics = bundle["test_metrics"]
    train_metrics = bundle["train_metrics"]
    numeric_schema = bundle["numeric_schema"]
    categorical_schema = bundle["categorical_schema"]

    st.title("🎓 Student Exam Score Predictor")
    st.caption(
        f"Powered by **{bundle['model_name']}** • Trained on **{bundle['dataset_rows_clean']:,}** "
        f"cleaned student records • Test R² = **{test_metrics['R2']:.4f}** • RMSE = **{test_metrics['RMSE']:.2f}**"
    )

    tab_predict, tab_batch, tab_insights = st.tabs(
        ["🎯 Single Prediction", "📂 Batch Prediction (Excel/CSV)", "📊 Model Insights & Diagnostics"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Interactive Prediction
    # ------------------------------------------------------------------
    with tab_predict:
        col_form, col_result = st.columns([1.15, 1.0], gap="large")

        user_input: dict[str, object] = {}
        with col_form:
            st.subheader("Student Profile Inputs")
            num_cols = list(numeric_schema.keys())
            cat_cols = list(categorical_schema.keys())

            c1, c2 = st.columns(2)
            for idx, col in enumerate(num_cols):
                meta = numeric_schema[col]
                target_col = c1 if idx % 2 == 0 else c2
                if meta["is_int"]:
                    user_input[col] = target_col.slider(
                        format_label(col),
                        min_value=int(meta["min"]),
                        max_value=int(meta["max"]),
                        value=int(round(meta["median"])),
                        step=1,
                    )
                else:
                    user_input[col] = target_col.slider(
                        format_label(col),
                        min_value=float(meta["min"]),
                        max_value=float(meta["max"]),
                        value=float(round(meta["median"], 1)),
                        step=0.5,
                    )

            c3, c4, c5 = st.columns(3)
            cat_containers = [c3, c4, c5]
            for idx, col in enumerate(cat_cols):
                options = categorical_schema[col]
                user_input[col] = cat_containers[idx % len(cat_containers)].selectbox(
                    format_label(col),
                    options=options,
                    index=0,
                )

        input_df = pd.DataFrame([user_input])
        predicted_score = float(predict_from_raw(input_df, bundle)[0])
        rmse = float(test_metrics["RMSE"])
        low_ci = max(0.0, predicted_score - rmse)
        high_ci = min(100.0, predicted_score + rmse)
        tier_label, tier_color = score_band(predicted_score)

        with col_result:
            st.subheader("Predicted Exam Outcome")
            st.markdown(
                f"""
                <div class="score-card">
                    <div class="score-sub">Estimated Final Exam Score</div>
                    <div class="score-value">{predicted_score:.1f} / 100</div>
                    <div class="score-sub">Expected Range (±1 RMSE): <b>{low_ci:.1f} – {high_ci:.1f}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<p style='margin-top:0.85rem;font-size:1.05rem;'>"
                f"Performance Band: <b style='color:{tier_color};'>{tier_label}</b></p>",
                unsafe_allow_html=True,
            )

            # Dynamic What-If Sensitivity Curve on primary driver (Study_Hours)
            if "Study_Hours" in numeric_schema:
                hours_meta = numeric_schema["Study_Hours"]
                hours_grid = np.linspace(hours_meta["min"], hours_meta["max"], 25)
                sim_df = pd.concat([input_df] * len(hours_grid), ignore_index=True)
                sim_df["Study_Hours"] = hours_grid
                sim_preds = predict_from_raw(sim_df, bundle)

                fig, ax = plt.subplots(figsize=(6.2, 3.2))
                ax.plot(hours_grid, sim_preds, color="#2563eb", linewidth=2.4, label="Predicted Trajectory")
                ax.scatter(
                    [float(user_input["Study_Hours"])],
                    [predicted_score],
                    color="#dc2626",
                    s=70,
                    zorder=5,
                    label="Current Input",
                )
                ax.set_title("What-If Analysis: Study Hours vs Predicted Score")
                ax.set_xlabel("Study Hours / Day")
                ax.set_ylabel("Predicted Score")
                ax.set_ylim(0, 105)
                ax.grid(True, linestyle="--", alpha=0.45)
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    # ------------------------------------------------------------------
    # TAB 2: Batch Prediction
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Upload Excel or CSV for Batch Scoring")
        expected_cols = bundle["raw_feature_cols"]
        st.info(
            "Required input columns: " + ", ".join(f"`{c}`" for c in expected_cols)
        )

        uploaded = st.file_uploader("Choose `.xlsx` or `.csv` file", type=["xlsx", "csv"])
        if uploaded is not None:
            batch_df = (
                pd.read_excel(uploaded)
                if uploaded.name.lower().endswith(".xlsx")
                else pd.read_csv(uploaded)
            )
            missing_cols = [c for c in expected_cols if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
            else:
                preds = predict_from_raw(batch_df[expected_cols], bundle)
                output_df = batch_df.copy()
                output_df["Predicted_Exam_Score"] = np.round(preds, 2)
                st.success(f"Generated predictions for {len(output_df):,} students.")
                st.dataframe(output_df.head(25), use_container_width=True)

                excel_buf = BytesIO()
                output_df.to_excel(excel_buf, index=False)
                st.download_button(
                    label="⬇️ Download Predictions (Excel)",
                    data=excel_buf.getvalue(),
                    file_name="predicted_student_scores.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

    # ------------------------------------------------------------------
    # TAB 3: Model Insights & Diagnostics
    # ------------------------------------------------------------------
    with tab_insights:
        st.subheader("Model Performance Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test R² Score", f"{test_metrics['R2']:.4f}", f"Train: {train_metrics['R2']:.4f}")
        m2.metric("Adjusted R²", f"{test_metrics['Adjusted_R2']:.4f}")
        m3.metric("Test RMSE", f"{test_metrics['RMSE']:.2f} pts")
        m4.metric("Test MAE", f"{test_metrics['MAE']:.2f} pts")

        st.markdown("#### Linear Family Model Comparison (5-Fold CV & Test Set)")
        comp_df = pd.DataFrame(bundle["model_comparison"])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        col_coef, col_diag = st.columns(2)
        with col_coef:
            coef_img = SCREENSHOT_DIR / "feature_coefficients.png"
            if coef_img.exists():
                st.image(str(coef_img), caption="Standardized Feature Coefficients", use_container_width=True)
        with col_diag:
            heat_img = SCREENSHOT_DIR / "correlation_heatmap.png"
            if heat_img.exists():
                st.image(str(heat_img), caption="Correlation Heatmap", use_container_width=True)

        diag_img = SCREENSHOT_DIR / "regression_diagnostics.png"
        if diag_img.exists():
            st.image(str(diag_img), caption="Actual vs Predicted & Residual Diagnostics", use_container_width=True)


if __name__ == "__main__":
    main()
