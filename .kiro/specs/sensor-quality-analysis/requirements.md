# Requirements Document

## Introduction

This specification defines a sensor quality analysis tool for the 3W dataset. The tool analyzes real well data to identify which wells have high-quality sensor readings for three critical variables: P-PDG (downhole pressure), P-TPT (topside pressure), and T-TPT (topside temperature). Since this is real-world data, sensors may have missing values or frozen readings that vary from well to well.

## Glossary

- **Well**: An oil well identified by a unique ID (e.g., WELL-00001)
- **Sensor**: A measurement device that records physical parameters (pressure, temperature)
- **P-PDG**: Downhole pressure gauge sensor
- **P-TPT**: Topside pressure transducer sensor
- **T-TPT**: Topside temperature transducer sensor
- **Missing Values**: Data points where sensor readings are absent (NaN/null)
- **Frozen Values**: Sensor readings that remain constant over time, indicating sensor malfunction
- **Quality Threshold**: A configurable percentage threshold to determine acceptable data quality
- **Dataset**: The 3W Petrobras dataset containing real well operational data
- **Event**: A specific operational condition or anomaly in well behavior
- **Instance**: A specific time-series recording of well data

## Requirements

### Requirement 1: Load Well Data

**User Story:** As a data analyst, I want to load well data from the 3W dataset, so that I can analyze sensor quality across different wells.

#### Acceptance Criteria

1. WHEN the system starts, THE System SHALL load parquet files from the dataset directory
2. WHEN loading data, THE System SHALL filter for real events only (not simulated data)
3. WHEN loading data, THE System SHALL include the three target sensors (P-PDG, P-TPT, T-TPT) and the class column
4. WHEN loading data, THE System SHALL preserve raw data without cleaning to enable quality assessment
5. WHEN a file cannot be loaded, THE System SHALL log the error and continue processing remaining files

### Requirement 2: Calculate Missing Value Percentage

**User Story:** As a data analyst, I want to calculate the percentage of missing values for each sensor in each well, so that I can identify wells with incomplete data.

#### Acceptance Criteria

1. WHEN analyzing a well instance, THE System SHALL calculate the percentage of NaN values for P-PDG
2. WHEN analyzing a well instance, THE System SHALL calculate the percentage of NaN values for P-TPT
3. WHEN analyzing a well instance, THE System SHALL calculate the percentage of NaN values for T-TPT
4. WHEN calculating percentages, THE System SHALL use the formula: (count_nan / total_rows) * 100
5. WHEN a sensor has zero total rows, THE System SHALL report 100% missing values

### Requirement 3: Detect Frozen Sensor Values

**User Story:** As a data analyst, I want to detect frozen sensor readings, so that I can identify malfunctioning sensors that report constant values.

#### Acceptance Criteria

1. WHEN analyzing sensor data, THE System SHALL calculate the standard deviation of non-null values
2. WHEN the standard deviation is below a configurable threshold, THE System SHALL flag the sensor as frozen
3. WHEN a sensor has fewer than 10 non-null values, THE System SHALL skip frozen value detection
4. WHEN calculating frozen percentage, THE System SHALL report the percentage of time the sensor was frozen
5. WHERE a frozen threshold is not specified, THE System SHALL use a default threshold of 0.001

### Requirement 4: Aggregate Quality Metrics by Well

**User Story:** As a data analyst, I want to see aggregated quality metrics for each well, so that I can compare sensor quality across different wells.

#### Acceptance Criteria

1. WHEN aggregating metrics, THE System SHALL group data by well ID
2. WHEN aggregating metrics, THE System SHALL calculate average missing percentage across all instances for each well
3. WHEN aggregating metrics, THE System SHALL calculate average frozen percentage across all instances for each well
4. WHEN aggregating metrics, THE System SHALL count the total number of instances per well
5. WHEN aggregating metrics, THE System SHALL list all event types present in each well

### Requirement 5: Generate Quality Report

**User Story:** As a data analyst, I want to generate a formatted quality report, so that I can easily identify wells with high-quality sensor data.

#### Acceptance Criteria

1. WHEN generating a report, THE System SHALL display results in a tabular format with wells as rows
2. WHEN displaying results, THE System SHALL show quality metrics for all three sensors (P-PDG, P-TPT, T-TPT)
3. WHEN displaying results, THE System SHALL sort wells by overall quality score (descending)
4. WHEN displaying results, THE System SHALL highlight wells that meet quality thresholds for all three sensors
5. WHEN displaying results, THE System SHALL include the number of instances analyzed per well

### Requirement 6: Filter Wells by Quality Criteria

**User Story:** As a data analyst, I want to filter wells based on quality criteria, so that I can identify wells suitable for further analysis.

#### Acceptance Criteria

1. WHEN filtering wells, THE System SHALL accept a configurable missing value threshold (default: 5%)
2. WHEN filtering wells, THE System SHALL accept a configurable frozen value threshold (default: 10%)
3. WHEN filtering wells, THE System SHALL return only wells where all three sensors meet both thresholds
4. WHEN no wells meet the criteria, THE System SHALL return an empty result with an informative message
5. WHERE quality thresholds are not specified, THE System SHALL use default values

### Requirement 7: Export Results

**User Story:** As a data analyst, I want to export quality analysis results, so that I can share findings with my team and use them in other tools.

#### Acceptance Criteria

1. WHEN exporting results, THE System SHALL save data to a CSV file
2. WHEN exporting results, THE System SHALL include all calculated quality metrics
3. WHEN exporting results, THE System SHALL use a timestamp in the filename to prevent overwrites
4. WHEN the export directory does not exist, THE System SHALL create it
5. WHEN export fails, THE System SHALL log the error and display it to the user

### Requirement 8: Display Progress Information

**User Story:** As a data analyst, I want to see progress information during analysis, so that I know the system is working and can estimate completion time.

#### Acceptance Criteria

1. WHEN processing files, THE System SHALL display a progress bar showing percentage complete
2. WHEN processing files, THE System SHALL display the current file being processed
3. WHEN processing completes, THE System SHALL display total processing time
4. WHEN processing completes, THE System SHALL display summary statistics (total wells, total instances)
5. WHEN an error occurs during processing, THE System SHALL display the error without stopping the entire analysis
