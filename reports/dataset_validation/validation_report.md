# Dataset Validation Report

## Purpose

This report validates the earlier dataset inspection using the original CSV files. It does not change source files, create missing records, interpolate values, combine flights, or train a model.

## Short answer

- The processed dataset contains **111 matched Lap IDs**, from 001 to 111.
- The README says there are **120 flights**. IDs 112–120 are not available in the processed GPS or telemetry directories.
- Lap033–Lap040 have telemetry files but their GPS files contain only a header and zero data rows.
- Lap068.csv is in the GPS directory, but it has telemetry columns. Lap068_gps.csv contains the GPS columns.
- Of 111 matched flights, 103 have a calculable timestamp overlap.
- The other eight are Lap033–Lap040, where GPS timestamps are unavailable.

## 1. Empty GPS recordings (Lap033–Lap040)

### What the files contain

Each of Lap033_gps.csv through Lap040_gps.csv is 200 bytes and contains one line: the 16-column GPS header. Pandas reads zero data rows.

The header is:

`time (us),GPS_fixType,GPS_numSat,GPS_coord[0],GPS_coord[1],GPS_altitude,GPS_speed (m/s),GPS_ground_course,GPS_hdop,GPS_eph,GPS_epv,GPS_velned[0],GPS_velned[1],GPS_velned[2],GPS_home_lat,GPS_home_lon`

### Corresponding files

All eight corresponding telemetry files exist in the telemetry directory and contain data:

- Lap033: telemetry file has 23,016 rows; GPS file has 0 rows.
- Lap034: telemetry file has 23,402 rows; GPS file has 0 rows.
- Lap035: telemetry file has 22,908 rows; GPS file has 0 rows.
- Lap036: telemetry file has 23,569 rows; GPS file has 0 rows.
- Lap037: telemetry file has 23,144 rows; GPS file has 0 rows.
- Lap038: telemetry file has 24,764 rows; GPS file has 0 rows.
- Lap039: telemetry file has 22,773 rows; GPS file has 0 rows.
- Lap040: telemetry file has 23,673 rows; GPS file has 0 rows.

No raw log file with the expected Lap filename exists for these IDs. The expected files would be LOG00033.TXT through LOG00040.TXT; all eight are absent from `rawdata`.

Therefore, the files are not empty because of a reader mistake. They are header-only source files. No GPS data can be recovered from the available processed files, and this validation did not invent any.

## 2. Lap068 classification

The GPS directory contains two Lap068 files:

- `Lap068.csv`: **59 rows and 126 columns**. It contains `loopIteration`, `time (us)`, `axisRate[0]`, `vbat (V)`, `BaroAlt (cm)`, `flightModeFlags (flags)`, and other telemetry columns.
- `Lap068_gps.csv`: **5 rows and 16 columns**. It contains `GPS_fixType`, `GPS_numSat`, `GPS_coord[0]`, `GPS_coord[1]`, and other GPS columns.

This means `Lap068.csv` is not a GPS recording. It is a telemetry recording placed in the GPS directory. Its filename follows the telemetry naming pattern used in the telemetry directory, while its location is inconsistent.

No file was moved or renamed.

## 3. Flight count discrepancy

- GPS directory files: 112
- Telemetry directory files: 110
- Raw log files: 26
- Matched Lap IDs: 111

The processed directories contain Lap001–Lap111. Lap068.csv is not an extra flight; it is the telemetry part of Lap068.

Missing Lap IDs from the processed data: 112, 113, 114, 115, 116, 117, 118, 119, 120.

The raw directory contains 26 files, and no raw file is available for Lap112–Lap120. The source directories therefore do not provide enough evidence to recover those flights.

## 4. Timestamp alignment

- Matched flights: 111
- Calculable overlap: 103
- No calculable overlap: 8
- Exact timestamp matches across valid recordings: 18486

Timestamps are preserved in their original unit: microseconds (`us`). The overlap duration is converted to seconds only for readability.

For 103 recordings, the GPS timestamp range is fully inside the telemetry timestamp range. The GPS overlap percentage is therefore 100% for every valid recording.

- Telemetry overlap percentage range: 81.343654% to 99.994459%.
- Telemetry overlap percentage median: 99.948263%.

The lowest telemetry overlap is Lap068 at 81.343654% because its GPS recording has only 5 rows and a 0.778279-second range.

The eight files without overlap are Lap033–Lap040. Their GPS files have no timestamp rows, so a range cannot be calculated.

## 5. Missing flightModeFlags values

Five telemetry recordings have empty `flightModeFlags (flags)` fields:

- Lap053: 6,018 missing values of 19,433 rows (30.967941%); 6,018 missing runs; maximum run length 1; first missing row 0; last missing row 19432.
- Lap054: 6,361 missing values of 20,190 rows (31.505696%); 6,361 missing runs; maximum run length 1; first missing row 0; last missing row 20189.
- Lap055: 6,172 missing values of 19,927 rows (30.973052%); 6,172 missing runs; maximum run length 1; first missing row 3; last missing row 19926.
- Lap056: 6,342 missing values of 20,499 rows (30.938095%); 6,342 missing runs; maximum run length 1; first missing row 7; last missing row 20496.
- Lap057: 1,242 missing values of 21,015 rows (5.910064%); 1,242 missing runs; maximum run length 1; first missing row 0; last missing row 4035.

The source CSV lines contain exactly 126 fields, so these are actual empty fields in the source data rather than a failed row count.

Lap053–Lap056 have many isolated, one-row missing runs spread across the recording. Lap057 has 1,242 missing values in the first 4,036 rows and no missing values afterward.

The adjacent `stateFlags (flags)` and `failsafePhase (flags)` fields are populated on many affected rows. This shows that the issue is field-specific rather than a complete row loss.

The available evidence cannot determine whether the upstream recorder did not provide these values or whether the export process removed them. It is safe to describe them as unavailable/empty source values, not to label them as a confirmed recorder failure.

## Generated validation files

- `flight_reconciliation.csv`: one row for Lap001–Lap120.
- `timestamp_alignment.csv`: one row for each matched Lap, including overlap percentages and alignment status.
- `validation_report.md`: this beginner-friendly evidence summary.

## Validation limits

- Raw logs are binary/encoded Blackbox files. Their filename numbers appear to correspond to Lap IDs, but the README does not document a separate raw-to-Lap mapping.
- The available raw log filename numbers do not include Lap033–Lap040 or Lap112–Lap120.
- No original file was modified.
