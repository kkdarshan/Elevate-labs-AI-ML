# Task 1: Data Cleaning & Preprocessing

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Import the dataset
df = pd.read_csv("Titanic-Dataset.csv")  # replace with your dataset path
print(df.head())
print(df.info())
print(df.describe())

# 2. Handle Missing Values
print("Missing values:\n", df.isnull().sum())

# Example: Fill Age with mean, Embarked with mode
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)  # Too many nulls

# 3. Convert Categorical → Numerical
# Label Encoding for Sex (binary)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# One-hot encoding for Embarked
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# 4. Normalize/Standardize
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[['Age','Fare']] = scaler.fit_transform(df[['Age','Fare']])

# 5. Detect & Remove Outliers (using Boxplot + IQR)
sns.boxplot(x=df['Fare'])
plt.show()

Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR

df = df[(df['Fare'] >= lower) & (df['Fare'] <= upper)]

print("Final cleaned dataset shape:", df.shape)
