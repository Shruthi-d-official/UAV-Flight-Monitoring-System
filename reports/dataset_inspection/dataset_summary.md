# Dataset Inspection Summary

## Scope and source

- Dataset root: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\raw\Speedybee DataSet`
- GPS source directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\raw\Speedybee DataSet\processed\GPS`
- Telemetry source directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\raw\Speedybee DataSet\processed\telemetry`
- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\dataset_inspection`
- Source files were read-only; no original data was modified.
- Flights were inspected independently; no flights were combined.

## README documentation

- Circuit: 3,981 m circuit
- Published flight count: 120
- Pitot caveat: Flights 117-120 were performed without a calibrated Pitot tube.
- README describes grouped CSV files as one CSV per flight and notes that the files open as one sheet in Excel.

## File counts and Lap matching

- Files found in GPS source directory: 112
- Files found in telemetry source directory: 110
- Schema-classified GPS recordings: 111
- Schema-classified telemetry recordings: 111
- Raw log files in `rawdata`: 26
- Matched Lap identifiers: 111
- GPS-only Lap identifiers: none
- Telemetry-only Lap identifiers: none

The schema classifier uses GPS and telemetry column markers. `Lap068.csv` was found in the GPS directory but its columns classify it as telemetry; it is therefore counted as telemetry and matched to `Lap068_gps.csv`.

## Timestamp, sampling and overlap

- GPS median sampling frequency across flights: 4.995866 Hz
- Telemetry median sampling frequency across flights: 61.694121 Hz
- GPS timestamp range: 88807453 to 3584370882 us
- Telemetry timestamp range: 88289601 to 3584507906 us
- Matched recordings with a calculable time-range overlap: 103
- Exact timestamp matches across all matched recordings: 18486
- Matched recordings without a calculable overlap: 033, 034, 035, 036, 037, 038, 039, 040
- GPS files with zero data rows: 033, 034, 035, 036, 037, 038, 039, 040

Sampling frequency is the reciprocal of the median positive timestamp difference. Timestamp values remain in microseconds in report columns;
duration is derived in seconds for readability.

## Missing values and duplicate records

- GPS overall missing-value percentage: 0.000000%
- Telemetry overall missing-value percentage: 0.006810%
- GPS duplicate rows (excluding first occurrence): 0
- Telemetry duplicate rows (excluding first occurrence): 0

`missing_values.csv` contains every file-column missing count and percentage.
`flight_summary.csv` contains per-Lap duplicate and missing-value summaries.

### Missing-value concentration

- `flightModeFlags (flags)` (flags): 26135 missing values across 5 file(s); largest file percentage 31.505696%.
- `servo[14]` (not explicit): 1 missing values across 1 file(s); largest file percentage 0.003629%.

## Representative GPS columns (Lap001)

| Column | Pandas dtype | Unit |
|---|---|---|
| `time (us)` | `int64` | us |
| `GPS_fixType` | `int64` | not explicit |
| `GPS_numSat` | `int64` | not explicit |
| `GPS_coord[0]` | `float64` | not explicit |
| `GPS_coord[1]` | `float64` | not explicit |
| `GPS_altitude` | `int64` | not explicit |
| `GPS_speed (m/s)` | `float64` | m/s |
| `GPS_ground_course` | `float64` | not explicit |
| `GPS_hdop` | `int64` | not explicit |
| `GPS_eph` | `int64` | not explicit |
| `GPS_epv` | `int64` | not explicit |
| `GPS_velned[0]` | `int64` | not explicit |
| `GPS_velned[1]` | `int64` | not explicit |
| `GPS_velned[2]` | `int64` | not explicit |
| `GPS_home_lat` | `float64` | not explicit |
| `GPS_home_lon` | `float64` | not explicit |

## Representative telemetry columns (Lap001)

| Column | Pandas dtype | Unit |
|---|---|---|
| `time (us)` | `int64` | us |
| `vbat (V)` | `float64` | V |
| `amperage (A)` | `float64` | A |
| `BaroAlt (cm)` | `int64` | cm |
| `rssi` | `int64` | not explicit |
| `gyroADC[0]` | `int64` | not explicit |
| `gyroADC[1]` | `int64` | not explicit |
| `gyroADC[2]` | `int64` | not explicit |
| `accSmooth[0]` | `int64` | not explicit |
| `accSmooth[1]` | `int64` | not explicit |
| `accSmooth[2]` | `int64` | not explicit |
| `accVib` | `int64` | not explicit |
| `attitude[0]` | `int64` | not explicit |
| `attitude[1]` | `int64` | not explicit |
| `attitude[2]` | `int64` | not explicit |
| `navEPH` | `int64` | not explicit |
| `navEPV` | `int64` | not explicit |
| `navPos[0]` | `int64` | not explicit |
| `navVel[0]` | `int64` | not explicit |
| `energyCumulative (mAh)` | `int64` | mAh |
| `flightModeFlags (flags)` | `str` | flags |
| `stateFlags (flags)` | `str` | flags |
| `failsafePhase (flags)` | `str` | flags |
| `wind[0]` | `int64` | not explicit |
| `IMUTemperature` | `int64` | not explicit |
| `baroTemperature` | `int64` | not explicit |
| `escRPM` | `int64` | not explicit |
| `escTemperature` | `int64` | not explicit |
| `activeWpNumber` | `int64` | not explicit |

## Potentially useful anomaly-detection parameters

These candidates are based on observed column names and are not labels or model features:

- GPS: `GPS_fixType`, `GPS_numSat`, `GPS_hdop`, `GPS_eph`, `GPS_epv`, `GPS_speed (m/s)`, `GPS_ground_course`, `GPS_altitude`, `GPS_coord[0]`, `GPS_coord[1]`, and `GPS_velned[0..2]`.
- Navigation: `navEPH`, `navEPV`, `navPos[0..2]`, `navVel[0..2]`, `navTgtVel[0..2]`, `navTgtPos[0..2]`, and `navAcc[0..2]`.
- Attitude/control: `attitude[0..2]`, `gyroADC[0..2]`, `gyroRaw[0..2]`, `accSmooth[0..2]`, `accVib`, `axisRate[0..2]`, `motor[0]`, and `servo[0..15]`.
- Power/health: `vbat (V)`, `amperage (A)`, `sagCompensatedVBat`, `powerSupplyImpedance`, `energyCumulative (mAh)`, `hwHealthStatus`, `rxSignalReceived`, `rxFlightChannelsValid`, `escRPM`, and `escTemperature`.
- Environment: `wind[0..2]`, `BaroAlt (cm)`, `IMUTemperature`, `baroTemperature`, and `rssi`.
- State/fault indicators: `flightModeFlags (flags)`, `stateFlags (flags)`, `failsafePhase (flags)`, `navState`, `navFlags`, and `activeWpNumber`.

## Important script sections

- `read_table`: selects `pandas.read_csv` or `pandas.read_excel` by extension.
- `detect_schema`: identifies GPS/telemetry using observed column markers.
- `timestamp_statistics`: converts timestamps numerically, computes ranges, positive intervals and median sampling frequency.
- `missing_rows`: creates one missing-value row per file-column.
- `flight_row`: keeps each Lap separate and calculates timestamp-range overlap plus exact timestamp intersections.
- `summary_markdown`: summarizes README facts and observed data without training a model or combining flights.

## Generated files

- `file_inventory.csv`: one row per discovered GPS/telemetry file.
- `missing_values.csv`: one row per file-column.
- `flight_summary.csv`: one row per Lap identifier.
- `dataset_summary.md`: this report.
