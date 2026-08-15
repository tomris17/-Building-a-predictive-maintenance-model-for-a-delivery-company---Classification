# Predictive Maintenance for Hardware Failure Detection

## Overview
This repository contains an end-to-end predictive maintenance pipeline designed to detect device failures using daily S.M.A.R.T. (Self-Monitoring, Analysis, and Reporting Technology) telemetry logs. The goal is to forecast hardware malfunctions in advance, enabling proactive maintenance and reducing unexpected downtime.

## Dataset Description
The dataset contains operational records collected across 1,168 unique devices over a multi-month period:
- **Total Records:** 124,494 daily observations
- **Target Variable (`failure`):**
  - Normal Operation (0): 124,388 samples (99.91%)
  - Device Failure (1): 106 samples (0.085%)
- **Attributes:** 9 telemetry sensor metrics (`attribute1` to `attribute9`) representing read error rates, throughput performance, power-on hours, and sector counts.

## Key Pipeline Steps

### 1. Data Cleaning and Preprocessing
- Verified data integrity and absence of missing values (`NaN`).
- Identified and removed `attribute8`, which was verified to be an exact duplicate of `attribute7`.
- Excluded non-numerical identifiers (`date`, `device`) from model training feature sets.

### 2. Handling Extreme Class Imbalance
- Applied stratified train-test splitting (`stratify=y`) to maintain the exact 0.085% failure ratio across both training and test sets.
- Implemented **Synthetic Minority Over-sampling Technique (SMOTE)** strictly on the training set (`X_train`) to prevent data leakage and balance minority failure instances.

### 3. Model Training and Evaluation
- Trained tree-based ensemble classifiers (e.g., Random Forest) on the resampled training data.
- Evaluated performance on the untouched, real-world test distribution using:
  - Precision, Recall, and F1-Score
  - Confusion Matrix Analysis
  - ROC-AUC Score

### 4. Feature Importance
- Analyzed feature importance scores to determine the primary telemetry indicators associated with device degradation (e.g., `attribute2`, `attribute4`, and `attribute7`).

## Installation and Requirements

To install the required dependencies:

```bash
pip install numpy pandas scikit-learn imbalanced-learn matplotlib seaborn jupyter
