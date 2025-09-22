Task 1: Data Cleaning & Preprocessing
The goal of this task is to learn how to clean and prepare raw data for machine learning.

Tools Used
1.Python
2.Pandas, NumPy
3.Matplotlib, Seaborn
4.Scikit-learn (for scaling)

Dataset
Titanic dataset (loaded directly from [GitHub](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)).

Steps:
Checked nulls, data types, and dataset overview.
Filled `Age` with mean, `Embarked` with mode, dropped `Cabin`.
Converted `Sex` to numerical (Label Encoding), applied One-Hot Encoding on `Embarked`.
Standardized `Age` and `Fare` using `StandardScaler`.
Visualized with boxplot and removed using IQR method.

Outputs
Clean dataset with no null values.
Encoded categorical variables.
Standardized numerical features.
Outliers removed.

Questions & Answers
1. Types of Missing Data: MCAR, MAR, MNAR.  
2. Handling Categorical Variables: Label Encoding, One-Hot Encoding.  
3. Normalization vs Standardization: Normalization → [0,1] range; Standardization → mean=0, std=1.  
4. Outlier Detection: Boxplot, Z-score, IQR.  
5. Importance of Preprocessing: Ensures better quality data and improves model accuracy.  
6. One-Hot vs Label Encoding: One-Hot for nominal, Label for ordinal data.  
7. Data Imbalance Handling: Oversampling (SMOTE), undersampling, class weights.  
8. Effect on Accuracy: Clean/preprocessed data boosts performance.  

Files in Repo
data_cleaning.ipynb 
dataclening.py
README.md
