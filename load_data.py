import pandas as pd

# Load the dataset
# The raw CSV has some unnamed extra columns and uses latin-1 encoding
df = pd.read_csv('spam.csv', encoding='latin-1')

# Keep only the columns we need and rename them
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Quick look at the data
print("First 5 rows:")
print(df.head())

print("\nShape of dataset (rows, columns):")
print(df.shape)

print("\nClass balance (spam vs ham):")
print(df['label'].value_counts())

print("\nPercentage breakdown:")
print(df['label'].value_counts(normalize=True) * 100)