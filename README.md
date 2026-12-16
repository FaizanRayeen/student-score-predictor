# 🎓 Student Exam Score Predictor (Linear Regression)

An end-to-end, modular Machine Learning project that predicts a student's final exam score (`0–100`) using **Multiple Linear Regression**, complete with automated data cleaning, exploratory data analysis (EDA), feature engineering, leak-free `scikit-learn` preprocessing pipelines, `joblib` serialization, and an interactive **Streamlit** web application ready for cloud deployment.

---

## Key Highlights

- **Dataset (`Data/student_scores.xlsx` & `.csv`)**: **1,518** student records across 8 predictive features (`Study_Hours`, `Attendance_Pct`, `Previous_Score`, `Sleep_Hours`, `Practice_Papers`, `Extracurricular`, `Internet_Access`, `Study_Mode`) and target `Exam_Score`.
- **Clean Modular Pipeline**: Zero hardcoding in the notebook — dynamic schema discovery, reusable cleaning & feature engineering (`src/features.py`), and a leak-free `ColumnTransformer` + `Pipeline`.
- **Model Selection**: Compared `LinearRegression (OLS)`, `Ridge`, `Lasso`, and `ElasticNet` using 5-fold cross-validation; **Linear Regression (OLS)** achieved the best test performance.
- **Interactive Streamlit Frontend (`app.py`)**:
  - **Single Prediction**: Dynamic form generated from saved schema + live "What-If" study-hours sensitivity curve.
  - **Batch Scoring**: Upload `.xlsx` or `.csv` files and download predicted results in Excel.
  - **Model Insights**: Displays evaluation metrics, model comparison table, feature coefficients, and diagnostic plots.

---

## Model Performance

| Split | R² Score | Adjusted R² | MAE | MSE | RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train (80%)** | `0.9455` | `0.9450` | `2.3456` | `10.6003` | `3.2558` |
| **Test (20%)** | **`0.9530`** | **`0.9512`** | **`2.2362`** | **`8.2798`** | **`2.8775`** |
| **5-Fold CV Mean** | `0.9442` (± `0.0089`) | — | — | — | — |

---

## Project Structure

```text
student-score-predictor/
├── app.py                                              # Streamlit web application
├── requirements.txt                                    # Python dependencies
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   └── features.py                                     # Shared cleaning & feature engineering
├── Data/
│   ├── student_scores.xlsx                             # Primary Excel dataset (1,518 rows)
│   └── student_scores.csv                              # CSV copy of dataset
├── Notebook/
│   └── student_score_prediction_linear_regression.ipynb # Full ML pipeline notebook
├── Model/
│   ├── student_score_pipeline.joblib                   # Pipeline + schema + metrics bundle
│   └── linear_regression_model.pkl                     # Standalone serialized pipeline
└── Screenshots/
    ├── feature_distributions.png
    ├── categorical_impact.png
    ├── correlation_heatmap.png
    ├── scatter_plot.png
    ├── feature_coefficients.png
    └── regression_diagnostics.png
```

---

## Run Locally

```bash
git clone https://github.com/FaizanRayeen/student-score-predictor.git
cd student-score-predictor
pip install -r requirements.txt
streamlit run app.py
```

---

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (`FaizanRayeen/student-score-predictor`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select repository `FaizanRayeen/student-score-predictor`, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Cloud installs `requirements.txt` and serves the app directly using `Model/student_score_pipeline.joblib`.
