# Explainability Report

## Scope

- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\explainability`
- Explainability is descriptive.
- It does not establish causation or confirm hardware faults.

## Feature effects

The feature effect is the standardized difference between flagged and unflagged observations.

- `motor[0]__rolling_std_20` (motor): 2.955.
- `motor[0]__rolling_var_20` (motor): 2.916.
- `vbat (V)__rolling_std_20` (battery): 2.860.
- `motor[0]__rolling_std_5` (motor): 2.779.
- `amperage (A)__rolling_std_5` (current): 2.773.
- `amperage (A)__rolling_std_20` (current): 2.758.
- `accSmooth[0]__rolling_var_20` (accelerometer): 2.629.
- `vbat (V)__rolling_std_5` (battery): 2.622.
- `amperage (A)__rolling_var_20` (current): 2.572.
- `accSmooth[0]__rolling_std_20` (accelerometer): 2.503.
- `vbat (V)__rolling_var_20` (battery): 2.416.
- `motor[0]__rolling_var_5` (motor): 2.152.
- `amperage (A)__rolling_var_5` (current): 1.956.
- `vbat (V)__rolling_var_5` (battery): 1.866.
- `accSmooth[0]__rolling_var_5` (accelerometer): 1.467.

## Sensor-level summary

- motor: mean absolute effect 1.163, max 2.955.
- current: mean absolute effect 1.145, max 2.773.
- battery: mean absolute effect 1.036, max 2.860.
- accelerometer: mean absolute effect 0.755, max 2.629.
- navigation: mean absolute effect 0.594, max 1.046.
- gyroscope: mean absolute effect 0.587, max 1.425.
- attitude: mean absolute effect 0.490, max 1.063.
- barometric_altitude: mean absolute effect 0.345, max 0.825.
- signal: mean absolute effect 0.336, max 0.539.

## Lap010 unusual-versus-typical periods

This comparison uses the flight with the highest Isolation Forest anomaly percentage.

- `motor[0]__rolling_var_20`: flagged mean 6.188, unflagged mean 0.536, difference 5.652.
- `vbat (V)__rolling_var_20`: flagged mean 5.657, unflagged mean 0.362, difference 5.295.
- `amperage (A)__rolling_var_20`: flagged mean 5.248, unflagged mean 0.281, difference 4.967.
- `vbat (V)__rolling_std_20`: flagged mean 5.043, unflagged mean 0.708, difference 4.335.
- `motor[0]__rolling_std_20`: flagged mean 4.665, unflagged mean 0.794, difference 3.871.
- `amperage (A)__rolling_std_20`: flagged mean 4.347, unflagged mean 0.517, difference 3.830.
- `amperage (A)__rolling_var_5`: flagged mean 3.559, unflagged mean 0.062, difference 3.497.
- `vbat (V)__rolling_var_5`: flagged mean 3.504, unflagged mean 0.089, difference 3.415.
- `accSmooth[0]__rolling_var_20`: flagged mean 3.801, unflagged mean 0.417, difference 3.383.
- `vbat (V)__rolling_std_5`: flagged mean 3.788, unflagged mean 0.424, difference 3.363.

## SHAP status

SHAP was not used for the primary report because a generic KernelExplainer would require expensive per-observation model evaluations on 108 features, while the available feature-effect analysis already provides a direct descriptive explanation.

## Interpretation limits

- Feature importance is a descriptive difference, not a causal effect.
- A feature with a large difference can be correlated with other features.
- The model may flag unusual but non-faulty behavior.
- Sensor-level effects should not be interpreted as component failure evidence.

## Generated files

- `feature_importance.csv`
- `sensor_analysis.csv`
- `typical_vs_unusual.csv`
- `explainability_report.md`
