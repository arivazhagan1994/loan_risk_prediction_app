# Loan Risk Prediction Dashboard

An interactive, production-ready Flask web application that serves a predictive machine learning pipeline for assessing loan application risks. The application utilizes a pre-trained XGBoost classifier (`loan_risk_model.pkl`) and a `StandardScaler` (`scaler.pkl`) to perform real-time risk classification ('High Risk' vs. 'Low Risk') along with precise statistical default probabilities.

## 🚀 Key Features

- **Exact Preprocessing Alignment:** Replicates the notebook's data pipeline exactly, including categorical One-Hot encodings, specific field sorting, and custom dynamic `Age_Group` binning logic.
- **Robust Client & Server Validation:** Prevents data errors through built-in boundary checks (e.g., preventing negative incomes or ensuring current job tenure does not exceed total work experience).
- **Polished Fintech UI:** Built with Bootstrap 5, featuring an asynchronous submission workflow (no page reloads) and a decoupled, high-visibility typographic display for the probability score to guarantee readability at all percentages.

---

## 📁 Project Directory Structure

Ensure your local directory is organized as follows before launching the application:

```text
loan_risk_prediction_app/
│
├── app.py                     # Flask backend routing & model inference pipeline
├── requirements.txt           # Python dependency specifications
├── loan_risk_model.pkl        # Pre-trained XGBoost model artifact
├── scaler.pkl                 # Pre-trained StandardScaler artifact
│
├── templates/
│   └── index.html             # Dashboard responsive HTML structure
│
└── static/
    ├── css/
    │   └── style.css          # Custom styling layer
    └── js/
        └── script.js          # Form validation & asynchronous Fetch API handler
