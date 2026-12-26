# Model Data Preparation Report

## Scope

- Feature root: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed\features`
- Model-ready root: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed\model_ready`
- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\model_preparation`
- No machine-learning model was trained.
- No anomaly labels were created.
- No interpolation was performed.

## Flight-wise split

- Training flights: 77
- Validation flights: 17
- Test flights: 17

The split is performed on unique Lap IDs before row-level data is selected. A flight cannot appear in more than one split.

## Feature selection

- Selected feature columns: 108

The selected features include the original numerical parameter values and its 5-row/20-row rolling mean, standard deviation, minimum, maximum, variance, and rate-of-change features.

The selected parameters cover battery voltage, current, barometric altitude, signal strength, gyroscope, accelerometer, attitude, motor output, GPS speed and altitude, and navigation velocity.

## Missing and invalid values

- Infinite values are converted to missing values.
- Median imputation is fitted only on training flights.
- The imputer is applied to validation and test flights.
- The original feature files are not modified.

Median imputation is used instead of interpolation because the source values are not guaranteed to be a continuous sequence and the task requires no fabricated observations.

## Scaling

- StandardScaler is fitted only on training flights.
- Validation and test flights use the training-fitted scaler.
- Lap IDs and timestamps are preserved separately.

## Output rows

- Training rows: 306423
- Validation rows: 63830
- Test rows: 60712

## Generated files

- `train.parquet`, `validation.parquet`, `test.parquet`
- `imputer.joblib`
- `scaler.joblib`
- `feature_columns.json`
- `flight_split.csv`
- `model_data_report.md`
