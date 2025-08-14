import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

def load_data(file_path):
    """Load the dataset."""
    return pd.read_csv(file_path)

def clean_data(df):
    """Clean the dataset."""
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df.drop('customerID', axis=1, inplace=True)
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    df[binary_cols] = df[binary_cols].apply(lambda x: x.map({'Male':1, 'Female':0, 'Yes':1, 'No':0}))
    df = pd.get_dummies(df, columns=['MultipleLines', 'InternetService', 'OnlineSecurity',
                                     'OnlineBackup', 'DeviceProtection', 'TechSupport',
                                     'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'],
                        drop_first=True)
    return df

def scale_features(df, num_cols=['tenure', 'MonthlyCharges', 'TotalCharges']):
    """Scale numerical features."""
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    return df, scaler

def save_data(df, output_path):
    """Save processed data."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    raw_path = "data/raw/telco_churn.csv"
    processed_path = "data/processed/processed_data.csv"
    
    df = load_data(raw_path)
    df_cleaned = clean_data(df)
    df_scaled, scaler = scale_features(df_cleaned)
    save_data(df_scaled, processed_path)
    print(f"Processed data saved to {processed_path}")