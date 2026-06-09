'''
Importing all the necessary libraries
Streamlit was used for the purpose of building the web app
Plotly for the purpose of building the graphs
Sklearn for the purpose of building the regression model
'''

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

try:
    import plotly.graph_objects as go
except ModuleNotFoundError:
    class _MissingPlotly:
        class Figure:
            def __init__(self, *args, **kwargs):
                raise ModuleNotFoundError("plotly is required to run this app")

        class Scatter:  # type: ignore[override]
            def __init__(self, *args, **kwargs):
                raise ModuleNotFoundError("plotly is required to run this app")

    go = _MissingPlotly()  # type: ignore[assignment]

try:
    import streamlit as st
except ModuleNotFoundError:
    class _MissingStreamlit:
        def cache_data(self, *args, **kwargs):
            def decorator(func):
                return func

            return decorator

        cache_resource = cache_data

        def __getattr__(self, name):
            def _missing(*args, **kwargs):
                raise ModuleNotFoundError("streamlit is required to run this app")

            return _missing

    st = _MissingStreamlit()  # type: ignore[assignment]


APP_TITLE = "Anomaly Detection Using Linear Regression"
DATASET_NAME = "Dataset.xlsx"
FEATURE_COLUMNS = ["MVPA", "waist", "tnfa", "BMI"]
TARGET_COLUMN = "p16"
THRESHOLD = 3.0
INPUT_KEYS = FEATURE_COLUMNS + [TARGET_COLUMN]


@dataclass(frozen=True)
class ModelArtifacts:
    dataframe: pd.DataFrame
    scaler: StandardScaler
    pca: PCA
    regression_model: LinearRegression
    pca_regression_model: LinearRegression
    feature_matrix_scaled: np.ndarray
    pc1_values: np.ndarray
    y: np.ndarray
    mse: float
    xtx_inv: np.ndarray
    pca_xtx_inv: np.ndarray


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / DATASET_NAME


def rerun_app() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    st.experimental_rerun()


@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Missing required columns in Dataset.xlsx: " + ", ".join(missing_columns)
        )

    numeric_columns = required_columns
    df = df.copy()
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        mean_value = df[column].mean()
        if pd.isna(mean_value):
            raise ValueError(f"Column '{column}' contains no valid numeric values.")
        df[column] = df[column].fillna(mean_value)

    return df


@st.cache_resource(show_spinner=False)
def train_artifacts(path: str) -> ModelArtifacts:
    df = load_dataset(path)

    scaler = StandardScaler()
    feature_matrix = df[FEATURE_COLUMNS].astype(float)
    feature_matrix_scaled = scaler.fit_transform(feature_matrix)

    y = df[TARGET_COLUMN].astype(float).to_numpy()

    regression_model = LinearRegression()
    regression_model.fit(feature_matrix_scaled, y)
    y_pred = regression_model.predict(feature_matrix_scaled)
    mse = float(mean_squared_error(y, y_pred))
    r2 = float(r2_score(y, y_pred))

    pca = PCA(n_components=1)
    pc1_values = pca.fit_transform(feature_matrix_scaled)

    pca_regression_model = LinearRegression()
    pca_regression_model.fit(pc1_values, y)

    pca_design_matrix = np.column_stack([np.ones(pc1_values.shape[0]), pc1_values.ravel()])
    pca_xtx_inv = np.linalg.pinv(pca_design_matrix.T @ pca_design_matrix)
    pca_pred = pca_regression_model.predict(pc1_values)
    pca_sse = float(np.sum((y - pca_pred) ** 2))
    pca_dof = max(len(y) - 2, 1)
    pca_mse_reg = max(pca_sse / pca_dof, 1e-12)

    design_matrix = np.column_stack([np.ones(feature_matrix_scaled.shape[0]), feature_matrix_scaled])
    xtx_inv = np.linalg.pinv(design_matrix.T @ design_matrix)

    return ModelArtifacts(
        dataframe=df,
        scaler=scaler,
        pca=pca,
        regression_model=regression_model,
        pca_regression_model=pca_regression_model,
        feature_matrix_scaled=feature_matrix_scaled,
        pc1_values=pc1_values,
        y=y,
        mse=mse,
        xtx_inv=xtx_inv,
        pca_xtx_inv=pca_xtx_inv,
    )


def compute_prediction(artifacts: ModelArtifacts, user_values: dict[str, float]) -> dict[str, float | bool | str]:
    user_raw = pd.DataFrame(
        [[user_values[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
        dtype=float,
    )
    user_scaled = artifacts.scaler.transform(user_raw)
    user_pc1 = artifacts.pca.transform(user_scaled)

    predicted_p16 = float(artifacts.regression_model.predict(user_scaled)[0])  # Full-model prediction
    actual_p16 = float(user_values[TARGET_COLUMN])
    residual = actual_p16 - predicted_p16

    n = artifacts.feature_matrix_scaled.shape[0]
    p = len(FEATURE_COLUMNS)

    design_row = np.concatenate(([1.0], user_scaled.ravel()))
    leverage = float(design_row @ artifacts.xtx_inv @ design_row.T)
    leverage = min(max(leverage, 0.0), 0.999999)

    # Convert training MSE (SSE/n) to regression variance estimate SSE/(n-p-1).
    mse_reg = max(float(artifacts.mse) * n / max(n - p - 1, 1), 1e-12)

    # For a new user input (out-of-sample), use predictive variance with (1 + h).
    standardized_residual = residual / np.sqrt(mse_reg * max(1.0 + leverage, 1e-12))

    # Keep the notebook's transformation only when it is mathematically valid.
    numer = max(n - p - 2, 1)
    denom_raw = (n - p - 1) - standardized_residual ** 2
    if denom_raw > 0:
        studentized_residual = standardized_residual * np.sqrt(numer / denom_raw)
    else:
        studentized_residual = standardized_residual

    is_anomaly = bool(studentized_residual >= THRESHOLD and residual > 0)
    status_label = "Anomaly detected" if is_anomaly else "No anomaly detected"

    return {
        "predicted_p16": predicted_p16,
        "actual_p16": actual_p16,
        "residual": residual,
        "standardized_residual": float(standardized_residual),
        "studentized_residual": float(studentized_residual),
        "is_anomaly": is_anomaly,
        "status_label": status_label,
        "user_pc1": float(user_pc1[0, 0]),
        "leverage": leverage,
    }


def build_plot(artifacts: ModelArtifacts, result: dict[str, float | bool | str]) -> go.Figure:
    pc1 = artifacts.pc1_values.ravel()
    y = artifacts.y
    user_pc1 = float(result["user_pc1"])
    actual_p16 = float(result["actual_p16"])
    expected_p16 = float(result["predicted_p16"])
    status_label = str(result["status_label"])
    studentized_residual = float(result["studentized_residual"])

    x_min = float(pc1.min())
    x_max = float(pc1.max())
    x_padding = (x_max - x_min) * 0.08 if x_max != x_min else 1.0
    line_x = np.linspace(x_min - x_padding, x_max + x_padding, 200).reshape(-1, 1)
    line_y = artifacts.pca_regression_model.predict(line_x)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pc1,
            y=y,
            mode="markers",
            name="Training data",
            marker=dict(size=9, color="rgba(37, 99, 235, 0.55)", line=dict(width=0.5, color="#1d4ed8")),
            hovertemplate="PC1=%{x:.3f}<br>p16=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_x.ravel(),
            y=line_y,
            mode="lines",
            name="PCA linear fit",
            line=dict(color="#111827", width=3),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[user_pc1],
            y=[actual_p16],
            mode="markers",
            name="User actual p16",
            marker=dict(size=15, color="#dc2626", symbol="circle", line=dict(width=2, color="#7f1d1d")),
            hovertemplate="User point<br>PC1=%{x:.3f}<br>p16=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[user_pc1],
            y=[expected_p16],
            mode="markers",
            name="Expected p16",
            marker=dict(size=15, color="#16a34a", symbol="x", line=dict(width=3)),
            hovertemplate="Expected value<br>PC1=%{x:.3f}<br>p16=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_annotation(
        x=user_pc1,
        y=expected_p16,
        xref="x",
        yref="y",
        ax=user_pc1,
        ay=actual_p16,
        axref="x",
        ayref="y",
        text="",
        showarrow=True,
        arrowhead=3,
        arrowwidth=3,
        arrowcolor="#ef4444",
    )

    annotation_color = "#b91c1c" if result["is_anomaly"] else "#166534"
    annotation_bg = "rgba(254, 226, 226, 0.95)" if result["is_anomaly"] else "rgba(220, 252, 231, 0.95)"
    fig.add_annotation(
        x=0.02,
        y=0.98,
        xref="paper",
        yref="paper",
        text=(
            f"<b>{status_label}</b><br>"
            f"Studentized residual: {studentized_residual:.2f}<br>"
        ),
        showarrow=False,
        align="left",
        bgcolor=annotation_bg,
        bordercolor=annotation_color,
        borderwidth=1,
        font=dict(color=annotation_color, size=13),
    )

    fig.update_layout(
        template="plotly_white",
        title=dict(
            text="PCA-based p16 regression and anomaly check",
            x=0.02,
            xanchor="left",
            font=dict(size=24, color="#111827"),
        ),
        xaxis=dict(title="PCA(MVPA, BMI, tnfa, waist)", zeroline=False, gridcolor="rgba(229,231,235,0.8)"),
        yaxis=dict(title="p16", gridcolor="rgba(229,231,235,0.8)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.02),
        height=720,
        margin=dict(l=50, r=30, t=90, b=50),
    )
    return fig


def initialize_state() -> None:
    if "show_results" not in st.session_state:
        st.session_state.show_results = False
    if "submitted_values" not in st.session_state:
        st.session_state.submitted_values = {}
    if "result" not in st.session_state:
        st.session_state.result = None

    for key in INPUT_KEYS:
        if key not in st.session_state:
            st.session_state[key] = ""


def reset_state() -> None:
    st.session_state.show_results = False
    st.session_state.submitted_values = {}
    st.session_state.result = None
    for key in INPUT_KEYS:
        st.session_state[key] = ""


st.set_page_config(page_title=APP_TITLE, layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 1.5rem;
        }
        .hero-card {
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 18px;
            padding: 1.1rem 1.2rem;
            background: linear-gradient(135deg, rgba(239,246,255,1) 0%, rgba(255,255,255,1) 100%);
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
        }
        .subtle-card {
            border: 1px solid rgba(203, 213, 225, 0.7);
            border-radius: 16px;
            padding: 1rem 1rem;
            background: rgba(248, 250, 252, 0.95);
        }
        .small-muted {
            color: #64748b;
            font-size: 0.94rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if not DATASET_PATH.exists():
    st.error(f"Could not find `{DATASET_NAME}` next to `app.py`.")
    st.stop()

artifacts: ModelArtifacts | None = None

try:
    artifacts = train_artifacts(str(DATASET_PATH))
except Exception as exc:  # pragma: no cover - surfaced in UI
    st.error(f"Failed to prepare the model: {exc}")
    st.stop()

assert artifacts is not None

initialize_state()

st.markdown(
    f"""
    <div class="hero-card">
        <h1 style="margin-bottom: 0.25rem;"> p16 Anomaly Detection</h1>
        <div class="small-muted">
            Machine Learning model to detect whether the person is at high risk of pre-mature aging. The results are for education purposes only and shall not be treated as a final diagnosis. Please consult a healthcare professional for any medical concerns.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.show_results:
    st.markdown("### Enter your values")
    with st.form("p16_input_form", clear_on_submit=False):
        left, right = st.columns(2)

        with left:
            st.text_input("Moderate-to-Vigorous Physical Activity", key="MVPA", placeholder="hours per day, e.g. 0.05")
            st.text_input("Waist", key="waist", placeholder="cm, e.g. 86")
        with right:
            st.text_input("TNF-a", key="tnfa", placeholder="log2 value, e.g. -6.184")
            st.text_input("BMI", key="BMI", placeholder="kg/m2, e.g. 28.4")

        st.text_input(
            "p16 biomarker",
            key="p16",
            placeholder="log2 value, e.g. -1.988",
        )

        submit_col, reset_col = st.columns([1, 1])
        submitted = submit_col.form_submit_button("Submit for prediction", use_container_width=True)
        reset_col.form_submit_button("Clear all fields", use_container_width=True, on_click=reset_state)

    if submitted:
        raw_values = {key: str(st.session_state.get(key, "")).strip() for key in INPUT_KEYS}
        missing = [key for key, value in raw_values.items() if value == ""]
        if missing:
            st.error("Please fill all input fields before submitting.")
        else:
            try:
                user_values = {key: float(raw_values[key]) for key in INPUT_KEYS}
            except ValueError:
                st.error("Please enter valid numeric values in all fields.")
            else:
                st.session_state.submitted_values = user_values
                st.session_state.result = compute_prediction(artifacts, user_values)
                st.session_state.show_results = True
                rerun_app()
else:
    result = st.session_state.get("result")
    if result is None:
        st.session_state.show_results = False
        rerun_app()

    banner = st.success if result["is_anomaly"] else st.info
    banner(
        f"{result['status_label']}: actual p16 is {float(result['actual_p16']) - float(result['predicted_p16']):.3f} from the expected value."
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Predicted p16", f"{float(result['predicted_p16']):.3f}")
    metric_cols[1].metric("Actual p16", f"{float(result['actual_p16']):.3f}")
    metric_cols[2].metric("Studentized residual", f"{float(result['studentized_residual']):.2f}")
    metric_cols[3].metric("Status", "Anomaly" if result["is_anomaly"] else "Normal")

    st.markdown("### Regression graph")
    fig = build_plot(artifacts, result)
    st.plotly_chart(fig, use_container_width=True)

    details_left, details_right = st.columns(2)
    st.markdown("---")
    if st.button("Back", use_container_width=True):
        reset_state()
        rerun_app()


