import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# =========================================
# INPUT & OUTPUT PATH
# =========================================
input_csv = "input_data.csv"
output_csv = "output_preprocessed.csv"

# =========================================
# LOAD DATA
# =========================================
df = pd.read_csv(input_csv)
print("Original Shape:", df.shape)

# =========================================
# 1. DATA CLEANING
# =========================================

# Replace infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop rows with missing values
df.dropna(inplace=True)

print("After Cleaning Shape:", df.shape)

# Optional: Noise reduction (moving average for numeric columns)
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].rolling(window=3, min_periods=1).mean()

# =========================================
# 2. ENCODING (Categorical → Numeric)
# =========================================
label_encoders = {}

for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("Encoding Done")

# =========================================
# 3. Z-SCORE NORMALIZATION
# =========================================
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("Z-score Normalization Done")

# =========================================
# SAVE OUTPUT CSV
# =========================================
df.to_csv(output_csv, index=False)
print("Processed CSV Saved as:", output_csv)
