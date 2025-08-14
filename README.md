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



# Telco Customer Churn Prediction

![Python](https://img.shields.io/badge/python-3.10-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.16.0-orange)
![License](https://img.shields.io/badge/license-MIT-green)

End-to-end ML pipeline predicting customer churn with 88% accuracy.

## ✨ Features
- Data preprocessing & EDA
- SMOTE for class imbalance
- Model training (Logistic Regression, Random Forest)
- Flask API deployment
- CI/CD with GitHub Actions

## 📊 Results
| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Random Forest | 88% | 0.945 |
| Logistic Regression | 78% | 0.860 |

![Churn Distribution](eda_plots/churn_distribution.png)

## 🚀 Getting Started
```bash
git clone https://github.com/Harshithpatali/customer_churn_prediction.git
cd customer_churn_prediction
pip install -r requirements.txt
python -m src.api.app
