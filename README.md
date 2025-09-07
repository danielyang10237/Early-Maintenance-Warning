# NAVSEA Project: Industrial Equipment Anomaly Detection

## Overview

This project implements multiple machine learning approaches for anomaly detection in HVAC marine AC plant systems aboard current naval ships. The project was developed for NAVSEA (Naval Sea Systems Command) to identify potential equipment failures and maintenance needs through advanced data analysis techniques.

## Project Structure

```
NAVSEA Project/
├── NAVSEA_Notebook.ipynb              # Main data preprocessing notebook
├── AutoEncoders.ipynb                 # Autoencoder-based anomaly detection
├── model1_data/                       # Isolation Forest model data
│   ├── SupervisedLearning.ipynb       # Isolation Forest implementation
│   ├── training_data1.csv            # Training dataset (949,130 rows)
│   ├── evaluation_data1.csv          # Evaluation dataset (49,955 rows)
│   ├── model1_anomalies.csv          # Detected anomalies from training
│   └── evaluation_anomalies.csv      # Detected anomalies from evaluation
├── model2_data/                       # Random Forest regression model data
│   ├── features_dataset_training_NAVSEA.csv    # Training features (346,552 rows)
│   ├── features_dataset_testing_NAVSEA.csv     # Testing features (38,506 rows)
│   ├── target_dataset_training_NAVSEA.csv      # Training targets (346,552 rows)
│   ├── target_dataset_testing_NAVSEA.csv       # Testing targets (38,506 rows)
│   ├── healthy_data_NAVSEA.csv        # Filtered healthy data (770,116 rows)
│   └── half_healthy_data_NAVSEA.csv   # Subsampled healthy data
├── model3_data/                       # Autoencoder model data
│   ├── normalized_data_NAVSEA.csv     # Normalized dataset (99,909 rows)
│   ├── training_data2.csv            # Training data (89,918 rows)
│   └── evaluation_data2.csv          # Evaluation data (9,991 rows)
├── all_data_NAVSEA.csv               # Original raw dataset (>200MB)
├── cleaned_data_NAVSEA.csv           # Initial cleaned data
├── cleaned2_data_NAVSEA.csv          # After feature selection
├── cleaned3_data_NAVSEA.csv          # After scaling
├── cleaned4_data_NAVSEA.csv          # After removing zero values
├── cleaned5_data_NAVSEA.csv          # After filtering erroneous readings
├── cleaned6_data_NAVSEA.csv          # Final cleaned dataset (999,254 rows)
├── training_data2.csv                # Additional training data
├── evaluation_data2.csv              # Additional evaluation data
└── NAVSEA/                          # Python virtual environment
```

**note that data is excluded from the repo due to size but the above diagram is how I set up my project repo structure**

## Data Description

The dataset contains sensor readings from industrial cooling water systems with the following key parameters:

### System Parameters
- **COND LIQUID TEMP**: Condenser liquid temperature
- **CW CAPACITY**: Cooling water capacity (scaled 0-10)
- **CW FLOW**: Cooling water flow rate
- **CW INLET PRES/TEMP**: Cooling water inlet pressure and temperature
- **CW OUTLET PRES/TEMP**: Cooling water outlet pressure and temperature
- **DISCHARGE PRES/TEMP**: Discharge pressure and temperature
- **EVAP LIQUID TEMP**: Evaporator liquid temperature
- **LO TO BRGS TEMP**: Lubricating oil to bearings temperature
- **LUBE OIL FILTER DP**: Lubricating oil filter differential pressure
- **LUBE OIL SUMP TEMP**: Lubricating oil sump temperature
- **MOTOR CURRENT**: Motor current draw
- **OIL PRES**: Oil pressure
- **REFRIGERANT LEVEL**: Refrigerant level
- **SUCTION PRES/TEMP**: Suction pressure and temperature
- **Heat Reject Medium Inlet/Outlet Pressure/Temperature**: Heat rejection medium parameters
- **Heat Reject Stariner Differential Pressure**: Heat rejection strainer differential pressure

## Models Implemented

### 1. Isolation Forest (Model 1)
- **Algorithm**: Isolation Forest from scikit-learn
- **Purpose**: Unsupervised anomaly detection
- **Configuration**:
  - 150 estimators
  - 1% contamination rate
  - Max samples: 65,536
- **Results**: Identifies outliers in the dataset based on isolation principles

### 2. Random Forest Regression (Model 2)
- **Algorithm**: Random Forest Regressor
- **Purpose**: Predict missing sensor readings and detect anomalies through prediction errors
- **Configuration**:
  - 20 estimators
  - Max depth: 30
- **Performance**:
  - Mean Squared Error: 0.998
  - R-squared: 0.836
- **Features**: 12 input features predicting 10 target variables

### 3. Autoencoder (Model 3)
- **Architecture**: 6-layer neural network with encoder-decoder structure
- **Purpose**: Reconstruction-based anomaly detection
- **Configuration**:
  - Input/Output: 22 dimensions
  - Hidden layers: 128 → 64 → 32 → 64 → 128
  - Activation: ReLU (hidden), Linear (output)
  - Optimizer: Adam
  - Loss: Mean Squared Error
- **Training**: 50 epochs with batch size 8

### Data Splits
- **Training Data**: 90-95% of cleaned data
- **Evaluation Data**: 5-10% of cleaned data
- **Random State**: 42 (for reproducibility)

## Performance Metrics
- **Isolation Forest**: Identifies 1% of data as anomalies
- **Random Forest**: 83.6% R² score for sensor prediction
- **Autoencoder**: MSE-based threshold for anomaly detection

## Dependencies

- Python 3.10+
- pandas
- scikit-learn
- tensorflow
- matplotlib
- numpy
