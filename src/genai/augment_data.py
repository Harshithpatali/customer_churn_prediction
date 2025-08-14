from imblearn.over_sampling import SMOTE
import pandas as pd
import os
from preprocess import clean_data  # Updated import

def load_processed_data(file_path):
    """Load processed data."""
    return pd.read_csv(file_path)

def generate_synthetic_data(df, n_samples=None, output_path="data/synthetic/synthetic_churn_data.csv"):
    """Generate synthetic churn samples using SMOTE."""
    # Ensure data is cleaned (in case raw data is provided)
    df = clean_data(df) if 'customerID' in df.columns else df
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Count original minority class samples (Churn=1)
    minority_count = y.value_counts()[1]
    print(f"Original number of Churn=Yes samples: {minority_count}")
    
    # Set n_samples to at least the original minority count if not specified
    if n_samples is None or n_samples < minority_count:
        n_samples = minority_count
        print(f"Setting n_samples to {n_samples} to match or exceed original minority count.")
    
    # Apply SMOTE
    smote = SMOTE(sampling_strategy={1: n_samples}, random_state=42)
    X_synthetic, y_synthetic = smote.fit_resample(X, y)
    
    # Combine synthetic features and target
    synthetic_df = pd.DataFrame(X_synthetic, columns=X.columns)
    synthetic_df['Churn'] = y_synthetic
    
    # Filter only synthetic churn samples (Churn == 1) and limit to requested number
    synthetic_df = synthetic_df[synthetic_df['Churn'] == 1].head(n_samples)
    
    # Save synthetic data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    synthetic_df.to_csv(output_path, index=False)
    print(f"Synthetic data saved to {output_path}")
    
    return synthetic_df

def combine_data(original_df, synthetic_df, output_path="data/processed/augmented_data.csv"):
    """Combine original and synthetic data."""
    # Ensure original data is cleaned
    original_df = clean_data(original_df) if 'customerID' in original_df.columns else original_df
    augmented_df = pd.concat([original_df, synthetic_df])
    augmented_df.to_csv(output_path, index=False)
    print(f"Augmented data saved to {output_path}")
    return augmented_df

if __name__ == "__main__":
    processed_path = "data/processed/processed_data.csv"
    synthetic_path = "data/synthetic/synthetic_churn_data.csv"
    augmented_path = "data/processed/augmented_data.csv"
    
    df = load_processed_data(processed_path)
    synthetic_df = generate_synthetic_data(df, n_samples=2000)
    augmented_df = combine_data(df, synthetic_df, augmented_path)