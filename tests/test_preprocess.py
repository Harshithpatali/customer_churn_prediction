import pandas as pd
import pytest
from preprocess import clean_data

def test_clean_data():
    # Create a test DataFrame with all required columns
    df = pd.DataFrame({
        'customerID': ['123-XYZ'],
        'gender': ['Male'],
        'Partner': ['No'],
        'Dependents': ['No'],
        'PhoneService': ['Yes'],
        'PaperlessBilling': ['Yes'],
        'TotalCharges': [' '],
        'Churn': ['Yes'],
        'MultipleLines': ['No'],
        'InternetService': ['DSL'],
        'OnlineSecurity': ['No'],
        'OnlineBackup': ['No'],
        'DeviceProtection': ['No'],
        'TechSupport': ['No'],
        'StreamingTV': ['No'],
        'StreamingMovies': ['No'],
        'Contract': ['Month-to-month'],
        'PaymentMethod': ['Electronic check']
    })
    cleaned_df = clean_data(df)
    assert cleaned_df['TotalCharges'].iloc[0] == 0
    assert 'customerID' not in cleaned_df.columns
    assert cleaned_df['gender'].iloc[0] == 1
    assert cleaned_df['Churn'].iloc[0] == 1
    assert 'MultipleLines_Yes' in cleaned_df.columns