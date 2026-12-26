"""Professional Streamlit dashboard for UAV anomaly monitoring.

The dashboard supports existing Lap files and uploaded CSV files. Uploaded
files can be raw telemetry/aligned data, processed feature data, or
model-ready scaled data. Isolation Forest inference is performed immediately.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
MODEL_READY_ROOT = PROCESSED_ROOT / "model_ready"
PREDICTION_ROOT = PROCESSED_ROOT / "predictions"
REPORT_ROOT = PROJECT_ROOT / "reports"
MODEL_ROOT = PROJECT_ROOT / "models" / "isolation_forest"

BASE_PARAMETERS = [
    "vbat (V)",
    "amperage (A)",
    "BaroAlt (cm)",
    "rssi",
    "gyroADC[0]",
    "accSmooth[0]",
    "attitude[0]",
    "motor[0]",
    "navVel[0]",
]


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top, #172554 0%, #07111f 42%, #020617 100%);
            color: #e5e7eb;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #020617 100%);
            border-right: 1px solid rgba(148,163,184,0.2);
        }
        [data-testid="stMetric"] {
            background: rgba(15,23,42,0.82);
            border: 1px solid rgba(56,189,248,0.18);
            border-radius: 16px;
            padding: 16px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.22);
        }
        [data-testid="stDataFrame"] {
            background: rgba(15,23,42,0.70);
            border-radius: 14px;
        }
        .hero {
            background: linear-gradient(120deg, rgba(14,165,233,0.20), rgba(99,102,241,0.15));
            border: 1px solid rgba(56,189,248,0.25);
            border-radius: 20px;
            padding: 26px;
            margin-bottom: 20px;
        }
        .status-normal {
            background: rgba(34,197,94,0.18);
            color: #86efac;
            border: 1px solid rgba(34,197,94,0.45);
            border-radius: 999px;
            padding: 8px 16px;
            display: inline-block;
            font-weight: 700;
        }
        .status-anomaly {
            background: rgba(239,68,68,0.18);
            color: #fca5a5;
            border: 1px solid rgba(239,68,68,0.45);
            border-radius: 999px;
            padding: 8px 16px;
            display: inline-block;
            font-weight: 700;
        }
        .small-note {
            color: #94a3b8;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_objects() -> dict[str, Any]:
    feature_columns = json.loads(
        (MODEL_READY_ROOT / "feature_columns.json").read_text(
            encoding="utf-8"
        )
    )
    return {
        "model": joblib.load(
            MODEL_ROOT / "isolation_forest_model.joblib"
        ),
        "imputer": joblib.load(MODEL_READY_ROOT / "imputer.joblib"),
        "scaler": joblib.load(MODEL_READY_ROOT / "scaler.joblib"),
        "feature_columns": feature_columns,
    }


@st.cache_data
def load_lap_ids() -> list[str]:
    inventory = pd.read_csv(
        REPORT_ROOT / "preprocessing_summary" / "preprocessing_inventory.csv",
        dtype={"lap_id": str},
    )
    return sorted(inventory["lap_id"].tolist())


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(
        REPORT_ROOT / "explainability" / "feature_importance.csv"
    )


@st.cache_data
def load_sensor_analysis() -> pd.DataFrame:
    return pd.read_csv(
        REPORT_ROOT / "explainability" / "sensor_analysis.csv"
    )


@st.cache_data
def load_flight_summaries() -> tuple[pd.DataFrame, pd.DataFrame]:
    isolation = pd.read_csv(
        REPORT_ROOT / "isolation_forest" / "flight_anomaly_summary.csv",
        dtype={"lap_id": str},
    )
    lstm = pd.read_csv(
        REPORT_ROOT / "lstm_autoencoder" / "lstm_flight_summary.csv",
        dtype={"lap_id": str},
    )
    return isolation, lstm


@st.cache_data
def load_existing_lap(lap_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    aligned_source = PROCESSED_ROOT / "aligned" / f"Lap{lap_id}_aligned.csv"
    telemetry_source = PROCESSED_ROOT / "telemetry" / f"Lap{lap_id}.csv"
    aligned_features = (
        PROCESSED_ROOT / "features" / "aligned" / f"Lap{lap_id}_features.parquet"
    )
    telemetry_features = (
        PROCESSED_ROOT
        / "features"
        / "telemetry"
        / f"Lap{lap_id}_features.parquet"
    )

    if aligned_features.exists():
        feature_frame = pd.read_parquet(aligned_features)
        source_frame = pd.read_csv(aligned_source, low_memory=False)
    elif telemetry_features.exists():
        feature_frame = pd.read_parquet(telemetry_features)
        source_frame = pd.read_csv(telemetry_source, low_memory=False)
    else:
        raise FileNotFoundError(f"No processed feature file for Lap{lap_id}.")

    return source_frame, feature_frame


def timestamp_series(frame: pd.DataFrame) -> pd.Series:
    for column in ("timestamp_us", "gps_time_us", "time (us)"):
        if column in frame.columns:
            timestamp = pd.to_numeric(frame[column], errors="coerce")
            if timestamp.notna().any():
                return timestamp
    raise ValueError(
        "A timestamp column is required: timestamp_us, gps_time_us, or time (us)."
    )


def create_rolling_features(
    frame: pd.DataFrame,
    parameters: list[str],
) -> pd.DataFrame:
    output: dict[str, pd.Series] = {}
    for parameter in parameters:
        if parameter not in frame.columns:
            continue
        series = pd.to_numeric(frame[parameter], errors="coerce")
        output[f"{parameter}"] = series
        output[f"{parameter}__rate_of_change"] = series.diff()
        for window in (5, 20):
            rolling = series.rolling(window=window, min_periods=1)
            output[f"{parameter}__rolling_mean_{window}"] = rolling.mean()
            output[f"{parameter}__rolling_std_{window}"] = rolling.std()
            output[f"{parameter}__rolling_min_{window}"] = rolling.min()
            output[f"{parameter}__rolling_max_{window}"] = rolling.max()
            output[f"{parameter}__rolling_var_{window}"] = rolling.var()
    return pd.DataFrame(output, index=frame.index)


def build_feature_matrix(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    available = [
        parameter
        for parameter in BASE_PARAMETERS
        if parameter in frame.columns
    ]
    derived = create_rolling_features(frame, available)
    feature_data: dict[str, pd.Series] = {}
    for column in feature_columns:
        feature_data[column] = (
            derived[column] if column in derived.columns else np.nan
        )
    return pd.DataFrame(feature_data, index=frame.index)


def run_inference(
    frame: pd.DataFrame,
    input_format: str,
    model_objects: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_columns = model_objects["feature_columns"]
    timestamp = timestamp_series(frame)

    if input_format == "Model-ready scaled CSV":
        missing = [
            column for column in feature_columns if column not in frame.columns
        ]
        if missing:
            raise ValueError(
                "Model-ready input is missing required feature columns: "
                + ", ".join(missing[:8])
            )
        feature_values = frame[feature_columns].replace(
            [np.inf, -np.inf], np.nan
        )
        scaled = feature_values.fillna(0.0).to_numpy(dtype=float)
    else:
        if all(column in frame.columns for column in feature_columns):
            feature_values = frame[feature_columns]
        else:
            feature_values = build_feature_matrix(frame, feature_columns)
        feature_values = feature_values.replace([np.inf, -np.inf], np.nan)
        imputed = model_objects["imputer"].transform(feature_values)
        scaled = model_objects["scaler"].transform(imputed)

    model = model_objects["model"]
    anomaly_score = -model.decision_function(scaled)
    anomaly_flag = (model.predict(scaled) == -1).astype(int)

    lap_ids = (
        frame["lap_id"].astype(str).str.zfill(3)
        if "lap_id" in frame.columns
        else pd.Series(["UPLOAD"] * len(frame), index=frame.index)
    )
    predictions = pd.DataFrame(
        {
            "lap_id": lap_ids,
            "timestamp_us": timestamp,
            "anomaly_score": anomaly_score,
            "anomaly_flag": anomaly_flag,
        },
        index=frame.index,
    )
    scaled_frame = pd.DataFrame(
        scaled,
        columns=feature_columns,
        index=frame.index,
    )
    return predictions, scaled_frame


def make_position_data(source_frame: pd.DataFrame) -> np.ndarray:
    required = {"GPS_coord[0]", "GPS_coord[1]"}
    if required.issubset(source_frame.columns):
        lat = pd.to_numeric(
            source_frame["GPS_coord[0]"], errors="coerce"
        ).to_numpy()
        lon = pd.to_numeric(
            source_frame["GPS_coord[1]"], errors="coerce"
        ).to_numpy()
        if "GPS_altitude" in source_frame.columns:
            altitude = pd.to_numeric(
                source_frame["GPS_altitude"], errors="coerce"
            ).to_numpy()
        else:
            altitude = np.zeros(len(source_frame))

        valid = np.isfinite(lat) & np.isfinite(lon)
        if valid.any():
            lat0 = float(lat[valid][0])
            lon0 = float(lon[valid][0])
            x = (lon - lon0) * 111320 * np.cos(np.deg2rad(lat0))
            y = (lat - lat0) * 110540
            z = np.nan_to_num(altitude, nan=0.0)
            return np.column_stack([x, y, z])

    count = len(source_frame)
    t = np.linspace(0, 2 * np.pi, max(count, 1))
    x = 4 * np.cos(t)
    y = 4 * np.sin(t)
    z = 2 + 0.8 * np.sin(2 * t)
    return np.column_stack([x, y, z])


def drone_figure(
    position: np.ndarray,
    trajectory: np.ndarray,
    status: str,
) -> go.Figure:
    x, y, z = position
    color = "#ef4444" if status == "ANOMALY" else "#22c55e"
    fig = go.Figure()

    if len(trajectory) > 1:
        fig.add_trace(
            go.Scatter3d(
                x=trajectory[:, 0],
                y=trajectory[:, 1],
                z=trajectory[:, 2],
                mode="lines",
                line={"color": "#38bdf8", "width": 4},
                name="Flight trajectory",
            )
        )

    arm_points = [
        (-0.45, -0.45),
        (0.45, 0.45),
        (-0.45, 0.45),
        (0.45, -0.45),
    ]
    for start, end in (
        (arm_points[0], arm_points[1]),
        (arm_points[2], arm_points[3]),
    ):
        fig.add_trace(
            go.Scatter3d(
                x=[x + start[0], x + end[0]],
                y=[y + start[1], y + end[1]],
                z=[z, z],
                mode="lines",
                line={"color": "#e5e7eb", "width": 7},
                showlegend=False,
            )
        )

    rotor_x = [x - 0.45, x + 0.45, x - 0.45, x + 0.45]
    rotor_y = [y - 0.45, y + 0.45, y + 0.45, y - 0.45]
    fig.add_trace(
        go.Scatter3d(
            x=rotor_x,
            y=rotor_y,
            z=[z, z, z, z],
            mode="markers",
            marker={
                "color": color,
                "size": 10,
                "symbol": "circle",
                "line": {"color": "#ffffff", "width": 2},
            },
            name="Drone rotors",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[x],
            y=[y],
            z=[z],
            mode="markers",
            marker={
                "color": color,
                "size": 14,
                "symbol": "diamond",
            },
            name="Drone",
        )
    )

    fig.update_layout(
        title=f"Drone simulation - {status}",
        height=580,
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        paper_bgcolor="rgba(2,6,23,0)",
        plot_bgcolor="rgba(2,6,23,0)",
        scene={
            "xaxis": {"title": "X", "backgroundcolor": "#020617"},
            "yaxis": {"title": "Y", "backgroundcolor": "#020617"},
            "zaxis": {"title": "Altitude", "backgroundcolor": "#020617"},
            "aspectmode": "data",
        },
        legend={"font": {"color": "#e5e7eb"}},
    )
    return fig


def line_plot(
    frame: pd.DataFrame,
    timestamp_column: str,
    columns: list[str],
    title: str,
) -> go.Figure:
    fig = make_subplots(
        rows=len(columns),
        cols=1,
        shared_xaxes=True,
        subplot_titles=columns,
    )
    for row_number, column in enumerate(columns, start=1):
        fig.add_trace(
            go.Scatter(
                x=frame[timestamp_column],
                y=pd.to_numeric(frame[column], errors="coerce"),
                mode="lines",
                name=column,
            ),
            row=row_number,
            col=1,
        )
    fig.update_layout(
        title=title,
        height=240 * len(columns),
        showlegend=False,
        paper_bgcolor="rgba(2,6,23,0)",
        plot_bgcolor="rgba(15,23,42,0.75)",
    )
    fig.update_xaxes(title_text="Timestamp", row=len(columns), col=1)
    return fig


def anomaly_plot(
    frame: pd.DataFrame,
    score_column: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame["timestamp_us"],
            y=frame[score_column],
            mode="lines",
            name="Score",
            line={"color": "#38bdf8", "width": 2},
        )
    )
    flagged = frame[frame["anomaly_flag"] == 1]
    fig.add_trace(
        go.Scatter(
            x=flagged["timestamp_us"],
            y=flagged[score_column],
            mode="markers",
            name="Potential anomaly",
            marker={"color": "#ef4444", "size": 7},
        )
    )
    fig.update_layout(
        title="Anomaly score over time",
        xaxis_title="Timestamp (us)",
        yaxis_title="Score",
        height=500,
        paper_bgcolor="rgba(2,6,23,0)",
        plot_bgcolor="rgba(15,23,42,0.75)",
    )
    return fig


def explain_current_row(
    scaled_row: pd.Series,
    feature_importance: pd.DataFrame,
) -> pd.DataFrame:
    top = scaled_row.abs().sort_values(ascending=False).head(6)
    importance_map = feature_importance.set_index("feature")
    rows = []
    for feature, scaled_value in top.items():
        effect = (
            float(importance_map.loc[feature, "absolute_standardized_mean_difference"])
            if feature in importance_map.index
            else np.nan
        )
        sensor = (
            str(importance_map.loc[feature, "sensor_family"])
            if feature in importance_map.index
            else "other"
        )
        if "__rolling_std" in feature or "__rolling_var" in feature:
            reason = "High variability" if scaled_value > 0 else "Low variability"
        elif scaled_value > 1.5:
            reason = "Above training-typical range"
        elif scaled_value < -1.5:
            reason = "Below training-typical range"
        else:
            reason = "Moderate deviation"
        rows.append(
            {
                "feature": feature,
                "sensor": sensor,
                "scaled_value": float(scaled_value),
                "reported_effect": effect,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def status_badge(status: str) -> str:
    css_class = "status-anomaly" if status == "ANOMALY" else "status-normal"
    return f'<span class="{css_class}">{status}</span>'


def initialize_simulator_state() -> None:
    if "simulator_running" not in st.session_state:
        st.session_state.simulator_running = False
    if "simulator_history" not in st.session_state:
        st.session_state.simulator_history = pd.DataFrame()
    if "simulator_previous_altitude" not in st.session_state:
        st.session_state.simulator_previous_altitude = 100.0
    if "simulator_x" not in st.session_state:
        st.session_state.simulator_x = 0.0
    if "simulator_y" not in st.session_state:
        st.session_state.simulator_y = 0.0
    if "simulator_start_us" not in st.session_state:
        st.session_state.simulator_start_us = time.time_ns() // 1000
    if "simulator_drop_event" not in st.session_state:
        st.session_state.simulator_drop_event = False


def generate_simulator_row() -> pd.DataFrame:
    altitude = float(st.session_state.sim_altitude)
    drop_amount = float(st.session_state.sim_drop_amount)
    if st.session_state.simulator_drop_event:
        altitude = max(0.0, altitude - drop_amount)
        st.session_state.simulator_drop_event = False

    speed = float(st.session_state.sim_speed)
    st.session_state.simulator_x += speed * 0.1
    st.session_state.simulator_y += speed * 0.03

    latitude = 39.2993 + st.session_state.simulator_y / 110540
    longitude = -0.615 + st.session_state.simulator_x / (
        111320 * np.cos(np.deg2rad(latitude))
    )
    timestamp_us = (
        st.session_state.simulator_start_us
        + len(st.session_state.simulator_history) * 1_000_000
    )

    row = {
        "time (us)": timestamp_us,
        "timestamp_us": timestamp_us,
        "GPS_coord[0]": latitude,
        "GPS_coord[1]": longitude,
        "GPS_altitude": altitude,
        "GPS_speed (m/s)": speed,
        "vbat (V)": float(st.session_state.sim_battery),
        "amperage (A)": float(st.session_state.sim_current),
        "BaroAlt (cm)": altitude * 100,
        "rssi": float(st.session_state.sim_rssi),
        "gyroADC[0]": float(st.session_state.sim_gyro),
        "accSmooth[0]": float(st.session_state.sim_acceleration),
        "attitude[0]": float(st.session_state.sim_roll),
        "attitude[1]": float(st.session_state.sim_pitch),
        "attitude[2]": float(st.session_state.sim_yaw),
        "motor[0]": float(st.session_state.sim_motor),
        "navVel[0]": speed,
    }
    return pd.DataFrame([row])


def evaluate_simulator_rules(
    row: pd.Series,
    previous_altitude: float,
) -> list[str]:
    reasons: list[str] = []
    altitude = float(row["GPS_altitude"])
    altitude_drop = previous_altitude - altitude

    if altitude_drop >= float(st.session_state.sim_drop_threshold):
        reasons.append(
            f"Sudden altitude drop: {altitude_drop:.2f} m "
            f"(threshold {st.session_state.sim_drop_threshold:.2f} m)"
        )
    if altitude < float(st.session_state.sim_min_altitude):
        reasons.append(
            f"Altitude below minimum: {altitude:.2f} m "
            f"(minimum {st.session_state.sim_min_altitude:.2f} m)"
        )
    if float(row["vbat (V)"]) < float(st.session_state.sim_low_battery):
        reasons.append(
            f"Battery below threshold: {row['vbat (V)']:.2f} V"
        )
    if float(row["amperage (A)"]) > float(st.session_state.sim_high_current):
        reasons.append(
            f"Current above threshold: {row['amperage (A)']:.2f} A"
        )
    if abs(float(row["attitude[0]"])) > float(
        st.session_state.sim_attitude_limit
    ):
        reasons.append(
            f"Roll above limit: {row['attitude[0]']:.2f} degrees"
        )
    if abs(float(row["attitude[1]"])) > float(
        st.session_state.sim_attitude_limit
    ):
        reasons.append(
            f"Pitch above limit: {row['attitude[1]']:.2f} degrees"
        )
    if abs(float(row["attitude[2]"])) > float(
        st.session_state.sim_attitude_limit
    ):
        reasons.append(
            f"Yaw above limit: {row['attitude[2]']:.2f} degrees"
        )
    return reasons


@st.fragment(run_every=1.0)
def live_monitoring_fragment(
    predictions: pd.DataFrame,
    scaled_features: pd.DataFrame,
    positions: np.ndarray,
    feature_importance: pd.DataFrame,
    batch_size: int,
) -> None:
    if not st.session_state.live_running:
        st.info("Monitoring is paused. Press Start to begin live reading.")
        return

    index = int(st.session_state.live_index)
    if index >= len(predictions):
        st.session_state.live_running = False
        st.success("Live monitoring completed.")
        return

    end = min(index + batch_size, len(predictions))
    batch = predictions.iloc[index:end]
    current = predictions.iloc[end - 1]
    anomaly_count = int(batch["anomaly_flag"].sum())
    status = "ANOMALY" if anomaly_count > 0 else "NORMAL"
    st.session_state.current_status = status
    st.session_state.current_timestamp = float(current["timestamp_us"])
    st.session_state.current_score = float(current["anomaly_score"])
    st.session_state.current_position = positions[end - 1]
    st.session_state.current_explanation = explain_current_row(
        scaled_features.iloc[end - 1],
        feature_importance,
    )

    st.markdown(status_badge(status), unsafe_allow_html=True)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Current timestamp", f"{current['timestamp_us']:.0f} us")
    metric_columns[1].metric("Anomaly score", f"{current['anomaly_score']:.6f}")
    metric_columns[2].metric("Batch anomalies", anomaly_count)
    metric_columns[3].metric("Rows read", end)

    if anomaly_count > 0:
        st.error(
            f"ANOMALY DETECTED: {anomaly_count} potential anomaly "
            f"observation(s) in the current batch."
        )
        st.toast("Anomaly alert triggered", icon="🚨")
    else:
        st.success("NORMAL: no potential anomaly detected in the current batch.")

    st.progress(end / len(predictions))
    st.plotly_chart(
        drone_figure(
            positions[end - 1],
            positions[:end],
            status,
        ),
        width="stretch",
        key="live-drone-chart",
    )
    st.session_state.alert_history.append(
        {
            "timestamp_us": float(current["timestamp_us"]),
            "status": status,
            "batch_anomalies": anomaly_count,
            "anomaly_score": float(current["anomaly_score"]),
        }
    )
    if st.session_state.alert_history:
        st.subheader("Alert history")
        st.dataframe(
            pd.DataFrame(st.session_state.alert_history).tail(20),
            width="stretch",
        )
    st.session_state.live_index = end


@st.fragment(run_every=1.0)
def live_simulator_fragment(
    model_objects: dict[str, Any],
    feature_importance: pd.DataFrame,
) -> None:
    if not st.session_state.simulator_running:
        st.info("Live simulator is paused. Press Start to begin recording.")
        return

    new_row = generate_simulator_row()
    history = st.session_state.simulator_history
    history = pd.concat([history, new_row], ignore_index=True)
    st.session_state.simulator_history = history

    predictions, scaled_features = run_inference(
        history,
        "Raw telemetry/aligned",
        model_objects,
    )
    current_prediction = predictions.iloc[-1]
    current_scaled = scaled_features.iloc[-1]
    current_row = history.iloc[-1]
    rule_reasons = evaluate_simulator_rules(
        current_row,
        float(st.session_state.simulator_previous_altitude),
    )
    model_anomaly = int(current_prediction["anomaly_flag"]) == 1
    status = "ANOMALY" if model_anomaly or rule_reasons else "NORMAL"

    st.session_state.simulator_previous_altitude = float(
        current_row["GPS_altitude"]
    )
    st.session_state.current_status = status
    st.session_state.current_timestamp = float(
        current_prediction["timestamp_us"]
    )
    st.session_state.current_score = float(
        current_prediction["anomaly_score"]
    )
    st.session_state.current_explanation = explain_current_row(
        current_scaled,
        feature_importance,
    )
    if rule_reasons:
        rule_rows = pd.DataFrame(
            [
                {
                    "feature": "Rule-based condition",
                    "sensor": "flight_rule",
                    "scaled_value": np.nan,
                    "reported_effect": np.nan,
                    "reason": reason,
                }
                for reason in rule_reasons
            ]
        )
        st.session_state.current_explanation = pd.concat(
            [
                st.session_state.current_explanation,
                rule_rows,
            ],
            ignore_index=True,
        )

    positions = make_position_data(history)
    current_position = positions[-1]
    st.session_state.current_position = current_position

    st.markdown(status_badge(status), unsafe_allow_html=True)
    metric_columns = st.columns(5)
    metric_columns[0].metric(
        "Altitude",
        f"{current_row['GPS_altitude']:.2f} m",
    )
    metric_columns[1].metric(
        "Battery",
        f"{current_row['vbat (V)']:.2f} V",
    )
    metric_columns[2].metric(
        "Current",
        f"{current_row['amperage (A)']:.2f} A",
    )
    metric_columns[3].metric(
        "Model score",
        f"{current_prediction['anomaly_score']:.6f}",
    )
    metric_columns[4].metric(
        "Rows recorded",
        len(history),
    )

    if status == "ANOMALY":
        alert_text = "ANOMALY DETECTED"
        if rule_reasons:
            alert_text += ": " + "; ".join(rule_reasons)
        elif model_anomaly:
            alert_text += ": Isolation Forest found an unusual pattern."
        st.error(alert_text)
        st.toast("Anomaly alert triggered", icon="🚨")
    else:
        st.success("NORMAL: the current flight values are within configured limits.")

    st.plotly_chart(
        drone_figure(
            current_position,
            positions,
            status,
        ),
        width="stretch",
        key="live-simulator-drone-chart",
    )

    st.session_state.alert_history.append(
        {
            "timestamp_us": float(current_prediction["timestamp_us"]),
            "status": status,
            "model_anomaly": int(model_anomaly),
            "rule_reasons": " | ".join(rule_reasons),
            "anomaly_score": float(current_prediction["anomaly_score"]),
        }
    )
    if st.session_state.alert_history:
        st.subheader("Live alert history")
        st.dataframe(
            pd.DataFrame(st.session_state.alert_history).tail(20),
            width="stretch",
        )

    st.download_button(
        "Download recorded live session",
        data=history.to_csv(index=False),
        file_name="live_uav_flight.csv",
        mime="text/csv",
        key="download-live-session",
    )


def render_overview(
    source_name: str,
    source_frame: pd.DataFrame,
    predictions: pd.DataFrame,
    model_objects: dict[str, Any],
) -> None:
    st.markdown(
        """
        <div class="hero">
        <h2>Intelligent UAV Flight Monitoring</h2>
        <p>Professional offline monitoring for uploaded UAV data, with real
        Isolation Forest inference and a 3D drone simulation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    columns = st.columns(4)
    columns[0].metric("Active source", source_name)
    columns[1].metric("Rows loaded", len(source_frame))
    columns[2].metric("Model features", len(model_objects["feature_columns"]))
    columns[3].metric(
        "Current anomalies",
        int(predictions["anomaly_flag"].sum()),
    )
    st.info(
        "Use Live Monitoring to read the uploaded file sequentially. "
        "Anomaly alerts are based on the saved Isolation Forest model."
    )


def render_flight_explorer(source_frame: pd.DataFrame) -> None:
    st.subheader("Flight data explorer")
    numeric_columns = [
        column
        for column in source_frame.columns
        if pd.api.types.is_numeric_dtype(source_frame[column])
    ]
    selected = st.multiselect(
        "Select parameters",
        numeric_columns,
        default=[
            column
            for column in [
                "vbat (V)",
                "amperage (A)",
                "GPS_speed (m/s)",
                "GPS_altitude",
            ]
            if column in numeric_columns
        ],
    )
    timestamp_column = (
        "timestamp_seconds"
        if "timestamp_seconds" in source_frame.columns
        else "time (us)"
        if "time (us)" in source_frame.columns
        else "gps_time_us"
        if "gps_time_us" in source_frame.columns
        else None
    )
    if selected and timestamp_column:
        st.plotly_chart(
            line_plot(
                source_frame,
                timestamp_column,
                selected,
                "Selected flight parameters",
            ),
            width="stretch",
            key="flight-explorer-chart",
        )
    st.dataframe(source_frame.head(300), width="stretch")


def render_anomaly_analysis(
    feature_importance: pd.DataFrame,
    sensor_analysis: pd.DataFrame,
) -> None:
    st.subheader("Why the current observation was flagged")
    explanation = st.session_state.current_explanation
    if explanation is None or explanation.empty:
        st.info("Start live monitoring to generate an explanation.")
        return

    st.write(
        f"Timestamp: {st.session_state.current_timestamp:.0f} us | "
        f"Score: {st.session_state.current_score:.6f}"
    )
    st.dataframe(explanation, width="stretch")

    chart = explanation.sort_values(
        "scaled_value", key=lambda values: values.abs(), ascending=False
    )
    fig = go.Figure(
        go.Bar(
            x=chart["scaled_value"],
            y=chart["feature"],
            orientation="h",
            marker={"color": "#38bdf8"},
        )
    )
    fig.update_layout(
        title="Top standardized feature deviations",
        height=420,
        paper_bgcolor="rgba(2,6,23,0)",
        plot_bgcolor="rgba(15,23,42,0.75)",
    )
    st.plotly_chart(fig, width="stretch", key="explanation-chart")

    st.subheader("Sensor family influence")
    st.dataframe(sensor_analysis, width="stretch")
    st.caption(
        "The explanation is descriptive. It does not establish causation or "
        "confirm a hardware failure."
    )


def render_model_comparison(
    selected_lap: str,
    isolation_summary: pd.DataFrame,
    lstm_summary: pd.DataFrame,
) -> None:
    st.subheader("Model comparison")
    isolation_row = isolation_summary[
        isolation_summary["lap_id"] == selected_lap
    ]
    lstm_row = lstm_summary[lstm_summary["lap_id"] == selected_lap]

    columns = st.columns(2)
    if not isolation_row.empty:
        columns[0].metric(
            "Isolation Forest anomaly %",
            f"{isolation_row['anomaly_percentage'].iloc[0]:.3f}%",
        )
    if not lstm_row.empty:
        columns[1].metric(
            "LSTM anomaly %",
            f"{lstm_row['anomaly_percentage'].iloc[0]:.3f}%",
        )

    st.write(
        "Isolation Forest detects unusual static feature combinations. "
        "The LSTM autoencoder detects unusual temporal reconstruction patterns."
    )
    st.dataframe(
        isolation_summary.sort_values(
            "anomaly_percentage", ascending=False
        ),
        width="stretch",
    )


def render_live_simulator(
    model_objects: dict[str, Any],
    feature_importance: pd.DataFrame,
    sensor_analysis: pd.DataFrame,
    isolation_summary: pd.DataFrame,
    lstm_summary: pd.DataFrame,
) -> None:
    initialize_simulator_state()

    st.title("Live UAV Flight Simulator")
    st.caption(
        "Interactive real-time flight recording with user-controlled "
        "altitude, battery, current, attitude, speed, and event triggers."
    )
    st.warning(
        "This is an interactive simulation, not a connection to a real drone."
    )

    tabs = st.tabs(
        [
            "Overview",
            "Live Recording",
            "Drone Simulation",
            "Anomaly Explanation",
            "Recorded Session",
            "Model Comparison",
        ]
    )

    history = st.session_state.simulator_history
    with tabs[0]:
        st.markdown(
            """
            <div class="hero">
            <h2>Interactive live flight recording</h2>
            <p>Adjust the drone controls in the sidebar, start the recorder,
            and watch every generated flight row be checked by the saved
            Isolation Forest model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        columns = st.columns(4)
        columns[0].metric("Rows recorded", len(history))
        columns[1].metric(
            "Current status",
            st.session_state.current_status,
        )
        columns[2].metric(
            "Model features",
            len(model_objects["feature_columns"]),
        )
        columns[3].metric(
            "Alert records",
            len(st.session_state.alert_history),
        )
        st.info(
            "The simulator creates one flight row every second. "
            "The model checks the row immediately. Rule-based conditions "
            "also detect sudden altitude drops and limit violations."
        )

    with tabs[1]:
        st.subheader("Live recording controls")
        control_columns = st.columns(4)
        if control_columns[0].button("Start live recording", type="primary"):
            st.session_state.simulator_running = True
            st.rerun()
        if control_columns[1].button("Pause recording"):
            st.session_state.simulator_running = False
            st.rerun()
        if control_columns[2].button("Reset recording"):
            st.session_state.simulator_running = False
            st.session_state.simulator_history = pd.DataFrame()
            st.session_state.simulator_previous_altitude = 100.0
            st.session_state.simulator_x = 0.0
            st.session_state.simulator_y = 0.0
            st.session_state.simulator_start_us = time.time_ns() // 1000
            st.session_state.current_status = "WAITING"
            st.session_state.current_explanation = pd.DataFrame()
            st.session_state.alert_history = []
            st.rerun()
        control_columns[3].metric(
            "Recording",
            "RUNNING" if st.session_state.simulator_running else "PAUSED",
        )

        live_simulator_fragment(
            model_objects,
            feature_importance,
        )

    with tabs[2]:
        st.subheader("3D drone simulation")
        status = st.session_state.current_status
        st.markdown(status_badge(status), unsafe_allow_html=True)
        if history.empty:
            st.info("Start live recording to move the drone.")
        else:
            positions = make_position_data(history)
            st.plotly_chart(
                drone_figure(
                    positions[-1],
                    positions,
                    "ANOMALY" if status == "ANOMALY" else "NORMAL",
                ),
                width="stretch",
                key="simulator-3d-drone",
            )

    with tabs[3]:
        render_anomaly_analysis(feature_importance, sensor_analysis)

    with tabs[4]:
        st.subheader("Recorded live session")
        if history.empty:
            st.info("No live rows have been recorded yet.")
        else:
            st.dataframe(history, width="stretch")
            st.download_button(
                "Download recorded live session",
                data=history.to_csv(index=False),
                file_name="live_uav_flight.csv",
                mime="text/csv",
                key="download-live-session-tab",
            )

    with tabs[5]:
        render_model_comparison(
            "LIVE",
            isolation_summary,
            lstm_summary,
        )


def main() -> None:
    st.set_page_config(
        page_title="Intelligent UAV Flight Monitoring",
        page_icon="🚁",
        layout="wide",
    )
    inject_styles()

    if "live_running" not in st.session_state:
        st.session_state.live_running = False
    if "live_index" not in st.session_state:
        st.session_state.live_index = 0
    if "current_status" not in st.session_state:
        st.session_state.current_status = "WAITING"
    if "current_explanation" not in st.session_state:
        st.session_state.current_explanation = pd.DataFrame()
    if "current_timestamp" not in st.session_state:
        st.session_state.current_timestamp = 0.0
    if "current_score" not in st.session_state:
        st.session_state.current_score = 0.0
    if "current_position" not in st.session_state:
        st.session_state.current_position = np.array([0.0, 0.0, 0.0])
    if "alert_history" not in st.session_state:
        st.session_state.alert_history = []
    initialize_simulator_state()

    model_objects = load_model_objects()
    feature_importance = load_feature_importance()
    sensor_analysis = load_sensor_analysis()
    isolation_summary, lstm_summary = load_flight_summaries()
    lap_ids = load_lap_ids()

    with st.sidebar:
        st.title("UAV Monitor")
        st.caption("Offline anomaly detection dashboard")
        source_mode = st.radio(
            "Data source",
            ["Existing Lap", "Upload CSV", "Live Simulator"],
            index=0,
        )
        selected_lap = "001"
        uploaded_file = None
        input_format = "Raw telemetry/aligned"
        if source_mode == "Live Simulator":
            st.subheader("Drone controls")
            st.slider(
                "Altitude (m)",
                min_value=0.0,
                max_value=300.0,
                value=100.0,
                step=1.0,
                key="sim_altitude",
            )
            st.slider(
                "Battery (V)",
                min_value=10.0,
                max_value=20.0,
                value=15.5,
                step=0.1,
                key="sim_battery",
            )
            st.slider(
                "Current (A)",
                min_value=0.0,
                max_value=30.0,
                value=7.0,
                step=0.1,
                key="sim_current",
            )
            st.slider(
                "GPS speed (m/s)",
                min_value=0.0,
                max_value=30.0,
                value=10.0,
                step=0.5,
                key="sim_speed",
            )
            st.slider(
                "Roll (degrees)",
                min_value=-180.0,
                max_value=180.0,
                value=0.0,
                step=1.0,
                key="sim_roll",
            )
            st.slider(
                "Pitch (degrees)",
                min_value=-180.0,
                max_value=180.0,
                value=0.0,
                step=1.0,
                key="sim_pitch",
            )
            st.slider(
                "Yaw (degrees)",
                min_value=-180.0,
                max_value=180.0,
                value=0.0,
                step=1.0,
                key="sim_yaw",
            )
            st.slider(
                "Gyroscope",
                min_value=-100.0,
                max_value=100.0,
                value=0.0,
                step=1.0,
                key="sim_gyro",
            )
            st.slider(
                "Acceleration",
                min_value=-500.0,
                max_value=500.0,
                value=0.0,
                step=5.0,
                key="sim_acceleration",
            )
            st.slider(
                "Motor output",
                min_value=0.0,
                max_value=2000.0,
                value=1500.0,
                step=10.0,
                key="sim_motor",
            )
            st.slider(
                "RSSI",
                min_value=0.0,
                max_value=1000.0,
                value=500.0,
                step=10.0,
                key="sim_rssi",
            )

            st.subheader("Anomaly conditions")
            st.slider(
                "Sudden drop threshold (m)",
                min_value=1.0,
                max_value=50.0,
                value=10.0,
                step=1.0,
                key="sim_drop_threshold",
            )
            st.slider(
                "One-time drop amount (m)",
                min_value=1.0,
                max_value=100.0,
                value=25.0,
                step=1.0,
                key="sim_drop_amount",
            )
            if st.button("Trigger sudden altitude drop", type="primary"):
                st.session_state.simulator_drop_event = True
            st.slider(
                "Minimum altitude (m)",
                min_value=0.0,
                max_value=100.0,
                value=20.0,
                step=1.0,
                key="sim_min_altitude",
            )
            st.slider(
                "Low battery threshold (V)",
                min_value=10.0,
                max_value=16.0,
                value=12.0,
                step=0.1,
                key="sim_low_battery",
            )
            st.slider(
                "High current threshold (A)",
                min_value=5.0,
                max_value=30.0,
                value=15.0,
                step=0.5,
                key="sim_high_current",
            )
            st.slider(
                "Attitude limit (degrees)",
                min_value=10.0,
                max_value=90.0,
                value=45.0,
                step=1.0,
                key="sim_attitude_limit",
            )
        elif source_mode == "Existing Lap":
            selected_lap = st.selectbox("Select Lap", lap_ids, index=0)
        else:
            uploaded_file = st.file_uploader(
                "Upload flight CSV",
                type=["csv"],
            )
            input_format = st.radio(
                "Input format",
                [
                    "Raw telemetry/aligned",
                    "Processed feature CSV",
                    "Model-ready scaled CSV",
                ],
                index=0,
            )
            selected_lap = "UPLOAD"

        if source_mode != "Live Simulator":
            batch_size = st.slider(
                "Live batch size",
                min_value=1,
                max_value=100,
                value=10,
            )
        st.markdown("---")
        st.write("Model status")
        st.success("Isolation Forest loaded")
        st.caption(
            f"{len(model_objects['feature_columns'])} features | "
            f"contamination {model_objects['model'].contamination}"
        )

    if source_mode == "Live Simulator":
        render_live_simulator(
            model_objects,
            feature_importance,
            sensor_analysis,
            isolation_summary,
            lstm_summary,
        )
        return

    try:
        if source_mode == "Existing Lap":
            source_frame, feature_frame = load_existing_lap(selected_lap)
            predictions, scaled_features = run_inference(
                feature_frame,
                "Processed feature CSV",
                model_objects,
            )
            source_name = f"Lap{selected_lap}"
            source_key = f"existing:{selected_lap}"
        else:
            if uploaded_file is None:
                st.warning("Upload a CSV file to begin monitoring.")
                st.stop()
            source_frame = pd.read_csv(uploaded_file)
            predictions, scaled_features = run_inference(
                source_frame,
                input_format,
                model_objects,
            )
            source_name = uploaded_file.name
            source_key = f"upload:{uploaded_file.name}"
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Unable to process the selected input: {error}")
        st.stop()

    if st.session_state.get("source_key") != source_key:
        st.session_state.source_key = source_key
        st.session_state.live_running = False
        st.session_state.live_index = 0
        st.session_state.current_status = "WAITING"
        st.session_state.current_explanation = pd.DataFrame()
        st.session_state.alert_history = []

    positions = make_position_data(source_frame)
    if len(positions) != len(predictions):
        st.error("Source and prediction row counts do not match.")
        st.stop()

    st.title("Intelligent UAV Flight Monitoring")
    st.caption(
        "Live uploaded-data playback | Isolation Forest anomaly detection | "
        "3D drone simulation"
    )

    tabs = st.tabs(
        [
            "Overview",
            "Live Monitoring",
            "Drone Simulation",
            "Anomaly Analysis",
            "Flight Explorer",
            "Model Comparison",
        ]
    )

    with tabs[0]:
        render_overview(
            source_name,
            source_frame,
            predictions,
            model_objects,
        )

    with tabs[1]:
        st.subheader("Live anomaly monitoring")
        control_columns = st.columns(4)
        if control_columns[0].button("Start live reading", type="primary"):
            st.session_state.live_running = True
            st.session_state.live_index = 0
            st.rerun()
        if control_columns[1].button("Pause"):
            st.session_state.live_running = False
            st.rerun()
        if control_columns[2].button("Reset"):
            st.session_state.live_index = 0
            st.session_state.live_running = False
            st.session_state.current_status = "WAITING"
            st.session_state.current_explanation = pd.DataFrame()
            st.session_state.alert_history = []
            st.rerun()
        control_columns[3].metric(
            "Rows",
            len(predictions),
        )

        live_monitoring_fragment(
            predictions,
            scaled_features,
            positions,
            feature_importance,
            batch_size,
        )

    with tabs[2]:
        st.subheader("3D drone simulation")
        status = st.session_state.current_status
        st.markdown(status_badge(status), unsafe_allow_html=True)
        index = min(
            max(int(st.session_state.live_index), 1),
            len(positions),
        )
        st.plotly_chart(
            drone_figure(
                positions[index - 1],
                positions[:index],
                "ANOMALY" if status == "ANOMALY" else "NORMAL",
            ),
            width="stretch",
            key="simulation-drone-chart",
        )
        st.caption(
            "The drone position uses GPS coordinates when available. "
            "Synthetic circular flight is used when GPS coordinates are absent."
        )

    with tabs[3]:
        render_anomaly_analysis(feature_importance, sensor_analysis)

    with tabs[4]:
        render_flight_explorer(source_frame)

    with tabs[5]:
        render_model_comparison(
            selected_lap,
            isolation_summary,
            lstm_summary,
        )


if __name__ == "__main__":
    main()
