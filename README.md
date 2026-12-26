# Intelligent UAV Flight Monitoring System

Offline UAV flight telemetry analysis and unsupervised anomaly detection for
the Speedybee/INAV dataset.

## Project overview

The project inspects, validates, preprocesses, analyzes, and models recorded
UAV flight telemetry. It includes:

- Per-Lap GPS and telemetry preprocessing
- Timestamp-based nearest matching
- Exploratory data analysis
- Rolling flight features
- Flight-wise train/validation/test preparation
- Isolation Forest anomaly detection
- LSTM autoencoder anomaly detection
- Explainability analysis
- Streamlit dashboard
- Professional uploaded-data dashboard with live anomaly alerts
- 3D drone simulation and anomaly explanations
- Automated tests

Potential anomalies are unusual observations. They do not independently
confirm hardware failure.

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Main commands

Run preprocessing:

```powershell
python src/preprocessing/preprocess_dataset.py
```

Run EDA:

```powershell
python src/eda/run_eda.py
```

Run feature engineering:

```powershell
python src/features/engineer_features.py
```

Prepare model-ready data:

```powershell
python src/models/prepare_model_data.py
```

Train Isolation Forest:

```powershell
python src/models/train_isolation_forest.py
```

Evaluate Isolation Forest:

```powershell
python src/evaluation/evaluate_isolation_forest.py
```

Train the LSTM autoencoder:

```powershell
python src/models/train_lstm_autoencoder.py
```

Compare models:

```powershell
python src/evaluation/compare_models.py
```

Run explainability:

```powershell
python src/explainability/analyze_anomalies.py
```

Run the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

The dashboard accepts:

- Raw telemetry/aligned CSV files
- Processed feature CSV files
- Model-ready scaled CSV files
- Interactive Live Simulator controls

Use the Live Monitoring tab to read the uploaded file in batches. The saved
Isolation Forest model runs immediately and displays NORMAL or ANOMALY alerts.

Use the Live Simulator source to adjust altitude, battery, current, speed,
attitude, gyroscope, acceleration, motor output, and RSSI. The simulator
creates one flight row per second, runs Isolation Forest inference, applies
rule-based altitude-drop and limit checks, updates the 3D drone, and records
the session as a downloadable CSV.

The Live Simulator is an interactive simulation. It is not a connection to
real drone hardware.

Run tests:

```powershell
python -m pytest -q tests
```

## Data limitations

- Lap033–Lap040 have telemetry but no GPS data.
- Lap068 GPS contains only five rows.
- Lap053–Lap057 contain missing `flightModeFlags (flags)` values.
- Lap105 contains two invalid `servo[14]` values.
- Lap112–Lap120 are unavailable.

These limitations are preserved in reports and outputs.

## Main reports

- `reports/FINAL_PROJECT_ANALYSIS.md`
- `reports/PROJECT_PROGRESS.md`
- `reports/dataset_inspection/dataset_summary.md`
- `reports/dataset_validation/validation_report.md`
- `reports/preprocessing_summary/preprocessing_report.md`
- `reports/eda/eda_report.md`
- `reports/feature_engineering/feature_report.md`
- `reports/model_preparation/model_data_report.md`
- `reports/isolation_forest/isolation_forest_report.md`
- `reports/model_evaluation/evaluation_report.md`
- `reports/lstm_autoencoder/lstm_autoencoder_report.md`
- `reports/model_comparison/model_comparison_report.md`
- `reports/explainability/explainability_report.md`
