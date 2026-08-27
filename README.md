# 📦 E-Commerce Order Intelligence & Logistics Predictor

## Overview
An end-to-end Machine Learning pipeline designed to predict late e-commerce deliveries. This project encompasses synthetic data generation (simulating real-world logistics correlations), data preprocessing, and the deployment of a Random Forest classification model achieving an ROC-AUC score of 0.794.

## Architecture & Technologies
*   **Machine Learning Engine:** Scikit-Learn (Random Forest)
*   **Data Processing:** Pandas, NumPy
*   **Model Serialization:** Joblib
*   **Evaluation Metric:** ROC-AUC

## Project Structure
`Ecommerce_ML_Predictor/`
*   `data/`: Synthetic generation of Olist datasets
*   `src/data_generator.py`: Injects real-world logistics correlation
*   `src/train_model.py`: ML training pipeline and evaluation
*   `src/predict.py`: Inference engine for new orders
*   `models/`: Serialized .pkl model artifacts
*   `requirements.txt`: Project dependencies

## How to Run Locally
1. Clone the repository and create a virtual environment (`python -m venv venv`).
2. Activate the environment and install dependencies: `pip install -r requirements.txt`
3. Generate the highly-correlated dataset: `python src/data_generator.py`
4. Train the AI classification model: `python src/train_model.py`
5. Test a new order prediction: `python src/predict.py`