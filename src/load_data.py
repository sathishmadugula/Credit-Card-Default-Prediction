
import pandas as pd

# Dataset path
file_path = "data/raw/default of credit card clients.xls"

# Load dataset with correct headers
df = pd.read_excel(file_path, header=1)

# Display first 5 rows
print("Dataset loaded successfully!")
print(df.head())

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Number of rows
print("\nTotal Rows:", df.shape[0])

# Number of columns
print("Total Columns:", df.shape[1])

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Target column distribution
target = "default payment next month"

print("\nTarget Distribution:")
print(df[target].value_counts())

print("\nTarget Percentage:")
print(df[target].value_counts(normalize=True) * 100)


from sklearn.model_selection import train_test_split

# Target column
target = "default payment next month"

# Select exactly 8,000 rows using stratified sampling
sampled_df, remaining_df = train_test_split(
    df,
    train_size=8000,
    stratify=df[target],
    random_state=42
)

# Save sampled dataset
sampled_df.to_csv(
    "data/processed/credit_card_default_8000.csv",
    index=False
)

# Verify the sampled dataset
print("\nSampled Dataset Shape:")
print(sampled_df.shape)

print("\nSampled Target Distribution:")
print(sampled_df[target].value_counts())

print("\nSampled Target Percentage:")
print(sampled_df[target].value_counts(normalize=True) * 100)
