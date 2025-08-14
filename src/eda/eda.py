import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from preprocess import clean_data  # Import from project root

def load_data(file_path):
    """Load dataset."""
    df = pd.read_csv(file_path)
    return clean_data(df) if 'customerID' in df.columns else df

def generate_eda_plots(df, output_dir="eda_plots"):
    """Generate EDA plots and stats."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Summary statistics
    with open(os.path.join(output_dir, "summary_stats.txt"), "w") as f:
        f.write(str(df.describe()))
    
    # Churn distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Churn', data=df)
    plt.title("Churn Distribution")
    plt.savefig(os.path.join(output_dir, "churn_distribution.png"))
    plt.close()
    
    # Numerical feature distributions
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for col in num_cols:
        plt.figure(figsize=(6, 4))
        sns.histplot(df[col], kde=True)
        plt.title(f"{col} Distribution")
        plt.savefig(os.path.join(output_dir, f"{col}_distribution.png"))
        plt.close()
    
    print(f"EDA completed. Plots and stats saved to {output_dir}")

if __name__ == "__main__":
    data_path = "data/processed/processed_data.csv"
    df = load_data(data_path)
    generate_eda_plots(df)