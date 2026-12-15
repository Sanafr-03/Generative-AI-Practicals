# Practical 7: Data Preprocessing using Python
# (Missing values, Normalization, Encoding)
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder

# 1. Create a sample dataset with missing values
data = {
    "Name":   ["Asha", "Ravi", "Meena", "Karan", "Priya", "Aman"],
    "Age":    [21, np.nan, 22, np.nan, 23, 21],
    "Gender": ["F", "M", "F", "M", "F", "M"],
    "Branch": ["CSE", "ECE", "CSE", "ME", "ECE", "CSE"],
    "Marks": [88, 76, np.nan, 85, 90, np.nan]
}
df = pd.DataFrame(data)
print("---- Original Dataset ----")
print(df.to_string(index=False))
print("\nMissing values per column:")
print(df.isnull().sum().to_string())

# 2. Handle missing values (mean imputation for numeric columns)
df["Age"]   = df["Age"].fillna(df["Age"].mean())
df["Marks"] = df["Marks"].fillna(df["Marks"].mean())
print("\n---- After Handling Missing Values ----")
print(df.to_string(index=False))

# 3. Normalization (Min-Max scaling -> range [0, 1])
mm = MinMaxScaler()
df[["Age_norm", "Marks_norm"]] = mm.fit_transform(df[["Age", "Marks"]])
print("\n---- After Min-Max Normalization ----")
print(df[["Name", "Age_norm", "Marks_norm"]].round(3).to_string(index=False))

# 4. Standardization (zero mean, unit variance)
sc = StandardScaler()
df[["Age_std", "Marks_std"]] = sc.fit_transform(df[["Age", "Marks"]])
print("\n---- After Standardization (Z-score) ----")
print(df[["Name", "Age_std", "Marks_std"]].round(3).to_string(index=False))

# 5. Encoding categorical variables
le = LabelEncoder()
df["Gender_enc"] = le.fit_transform(df["Gender"])                # Label encoding

one_hot = pd.get_dummies(df["Branch"], prefix="Branch")    # One-hot encoding
print("\n---- Label Encoding (Gender) ----")
print(df[["Name", "Gender", "Gender_enc"]].to_string(index=False))
print("\n---- One-Hot Encoding (Branch) ----")
print(pd.concat([df["Name"], one_hot.astype(int)],
                axis=1).to_string(index=False))
print("\nFinal preprocessed shape:", df.shape)
