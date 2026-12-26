# Feature Engineering Report

## Scope

- Processed data root: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed`
- Feature output root: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed\features`
- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\feature_engineering`
- Every Lap was processed independently.
- Rolling windows cannot cross Lap boundaries.
- Original timestamps and source units are preserved.
- Missing values are not replaced.
- No interpolation or artificial labels are used.

## Processing counts

- Aligned feature files: 102
- Telemetry-only feature files: 9
- Total feature flights: 111

Lap033–Lap040 and Lap068 use telemetry-only feature files.

## Feature design

For each available numeric parameter:

- Rolling mean for 5-row and 20-row windows.
- Rolling standard deviation for 5-row and 20-row windows.
- Rolling minimum and maximum for both windows.
- Rolling variance for both windows.
- Current-row minus previous-row rate of change.

The default rolling calculation is trailing and includes the current row. It does not use future observations.

The 5-row and 20-row windows are intentionally expressed in rows rather than seconds because the source recordings have different sampling rates:

- GPS is approximately 5 Hz.
- Telemetry is approximately 61.7 Hz.

For aligned files, the GPS row is the anchor and telemetry values are nearest-matched from preprocessing.

## Parameters

Telemetry/control parameters:

- vbat (V), amperage (A), BaroAlt (cm), rssi, gyroADC[0], gyroADC[1], gyroADC[2], accSmooth[0], accSmooth[1], accSmooth[2], attitude[0], attitude[1], attitude[2], motor[0]

GPS parameters:

- GPS_speed (m/s), GPS_altitude, GPS_velned[0], GPS_velned[1], GPS_velned[2], GPS_hdop, GPS_eph, GPS_epv

Navigation parameters:

- navVel[0], navVel[1], navVel[2], navAcc[0], navAcc[1], navAcc[2]

Navigation and flight-mode state columns are retained without replacement or encoding.

## Output format

Feature files are stored as compressed Parquet files for efficient storage. Each file contains one Lap only.

## Validation

- Total source rows processed: 430965
- Median feature column count: 346.0

## Generated files

- `data/processed/features/aligned/`: one feature file per aligned Lap.
- `data/processed/features/telemetry/`: one feature file per telemetry-only Lap.
- `feature_inventory.csv`: per-Lap source and output status.
- `feature_report.md`: this report.
