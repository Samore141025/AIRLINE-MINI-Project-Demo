# ✈️ SkyPulse: Aviation Intelligence Dashboard

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30.0-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-red.svg)](LICENSE)
[![Author](https://img.shields.io/badge/Author-samore141025-brightgreen.svg)](https://github.com/samore141025)

**SkyPulse** is a professional, high-fidelity aviation analytics platform designed to provide actionable insights into airline operations, flight delays, pricing trends, and passenger sentiment. Powered by Machine Learning, it offers predictive intelligence to optimize airline efficiency.

---

## 🌟 Key Features

- **🚀 Operational Intelligence:** Real-time metrics on On-Time Performance (OTP), flight volumes, and dispatch reliability.
- **🔮 AI Delay Prediction:** Advanced XGBoost model (75.16% accuracy) trained on 100,000+ flight records to predict delays based on route, time, and carrier.
- **📊 Precision Analytics:** Interactive temporal heatmaps and ranking leaderboards for airlines and hubs.
- **💸 Pricing Intelligence:** Insights into fare yields across classes and the impact of booking windows.
- **🌐 Global Trajectory Visualization:** 3D orthographic globe visualizing great-circle routes and hub connectivity.
- **🎭 Passenger Sentiment Analysis:** Correlation of digital feedback with operational performance.
- **🍃 Sustainability Index:** Estimated CO2 emissions and fuel optimization metrics.

---

## 🛠️ Technology Stack

- **Frontend:** Streamlit (Custom CSS for Premium Dark Mode)
- **Data Engineering:** Python, Pandas, Numpy
- **Machine Learning:** XGBoost, Scikit-Learn, Random Forest
- **Visualization:** Plotly Express, Plotly Graph Objects, NetworkX
- **Mapping:** Geo-spatial 3D Projection

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Samore141025/AIRLINE-MINI-Project-Demo.git
cd AIRLINE-MINI-Project-Demo
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Data & Train Model
```bash
python src/data_generator.py
python src/ml_model.py
```

### 4. Run the Dashboard
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
├── app.py                # Main Streamlit Dashboard
├── src/
│   ├── data_generator.py # Synthetic Aviation Data Engine
│   └── ml_model.py      # ML Pipeline (XGBoost/RandomForest)
├── data/                 # Generated Datasets (CSV)
├── models/               # Pre-trained ML Models (PKL)
├── reports/              # Project Documentation & Insights
├── assets/               # UI Backgrounds and Logos
└── requirements.txt      # System Dependencies
```

---

## 📄 License

This project is licensed under the **All Rights Reserved** terms.  
Copyright (c) 2026 **[samore141025](https://github.com/samore141025)**.

---

## 🤝 Contact

For enterprise inquiries or collaboration:
- **GitHub:** [@samore141025](https://github.com/samore141025)
