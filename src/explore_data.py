import pandas as pd

# Load transaction dataset
df = pd.read_csv("data/raw/transactions.csv")

# Inspect dataset
print("\nFirst five transactions:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal transactions:", len(df))
