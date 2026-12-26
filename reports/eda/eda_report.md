# Exploratory Data Analysis Report

## Scope

- Processed data root: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed`
- EDA report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\eda`
- Each flight was analyzed independently.
- No source files were modified.
- No missing values were interpolated.
- No anomaly labels or machine-learning models were created.

## Dataset counts

- Telemetry recordings analyzed: 111
- GPS recordings analyzed: 102
- Aligned recordings analyzed: 102
- Descriptive statistic rows: 5414
- IQR outlier rows: 5414

## Flight duration and record counts

- Telemetry duration range: 0.957 to 544.047 seconds.
- Median telemetry duration: 467.684 seconds.
- Telemetry row range: 59 to 33368.
- GPS row range: 1023 to 2843.

## Missing values

- Telemetry missing values: 26136
- GPS missing values: 0
- Aligned missing values: 1440

The missing-value report contains one row per Lap and column.
Missing `flightModeFlags (flags)` values remain unchanged.

## Outlier identification

Outliers are identified using the Tukey IQR rule (Q1 - 1.5*IQR and Q3 + 1.5*IQR).

- Total IQR outlier observations: 3506301

Highest outlier counts:

- Lap013 telemetry `navVel[0]`: 8708 (28.595%).
- Lap011 telemetry `navVel[0]`: 8217 (28.169%).
- Lap014 telemetry `navVel[0]`: 8134 (26.449%).
- Lap012 telemetry `navVel[0]`: 7936 (26.166%).
- Lap015 telemetry `navVel[0]`: 7866 (26.562%).
- Lap018 telemetry `navVel[0]`: 7590 (26.838%).
- Lap016 telemetry `navVel[0]`: 7520 (26.673%).
- Lap017 telemetry `navVel[0]`: 7248 (25.035%).
- Lap096 telemetry `navVel[0]`: 6960 (26.196%).
- Lap009 telemetry `navVel[0]`: 6919 (22.018%).

## Generated outputs

- `flight_summary.csv`: flight-wise duration, row counts, and missing-value summary.
- `descriptive_statistics.csv`: mean, median, standard deviation, minimum, quartiles, and maximum per Lap and parameter.
- `missing_values.csv`: missing count and percentage per Lap, recording type, and column.
- `outliers.csv`: IQR outlier counts and bounds per Lap and parameter.
- `correlation_matrix.csv`: representative Lap001 telemetry correlation matrix.
- `plots/`: histograms, boxplots, time-series plots, correlation heatmap, and aligned GPS/telemetry comparison.

## Interpretation limits

- Correlations describe association, not causation.
- IQR outliers are unusual observations, not confirmed faults.
- The aligned comparison uses nearest timestamp matches and does not imply exact sensor synchronization.
- Lap033–Lap040 are telemetry-only.
- Lap068 GPS is not included in GPS/aligned EDA because it has only five rows.
