@"
# Telco Customer Churn Prediction

An end-to-end machine learning pipeline to predict customer churn using:
- Data preprocessing
- EDA and visualization
- Synthetic data generation (SMOTE)
- Model training (Logistic Regression, Random Forest)
- Flask API deployment

## Results
- **Random Forest Model**: 88% accuracy, 0.945 ROC-AUC
- **Logistic Regression**: 78% accuracy, 0.860 ROC-AUC

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Run pipeline: `bash scripts/run_pipeline.sh`
3. Start API: `python src/api/app.py`
"@ | Out-File -FilePath README.md -Encoding utf8