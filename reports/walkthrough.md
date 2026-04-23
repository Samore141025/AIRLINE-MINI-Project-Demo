# System Walkthrough & Technical Guide

## 1. Data Generation Stage
The pipeline starts with `src/data_generator.py`. This module uses statistical distributions (Normal, Dirichlet) to simulate realistic flight timings, delay causes (Weather, Carrier), and pricing tiers.
- **Run Command:** `python src/data_generator.py`

## 2. Machine Learning Pipeline
The `src/ml_model.py` performs the following:
- **Preprocessing:** Label encoding for categorical routes (BOM -> DEL) and standard scaling.
- **Model Comparison:** Evaluates Logistic Regression, Random Forest, and XGBoost.
- **Serialization:** Saves the best candidate and scalers to the `models/` directory.
- **Run Command:** `python src/ml_model.py`

## 3. Dashboard Interface
The `app.py` script initializes the Streamlit server. It loads cached data to ensure high performance and provides the following perspectives:
- **Global Map:** 3D visualization of airline reach.
- **Delay Predictor:** Form-based inference for passenger flights.
- **Revenue Deep Dive:** Analyzing the 'Booking Window' impact on fares.

## 4. Environment Setup
Ensure Python 3.9+ is installed. The `requirements.txt` includes essential packages like `streamlit`, `plotly`, `xgboost`, and `networkx`.
