# AI Hiring Audit System

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# 1 Load Dataset
# -----------------------------
data = pd.read_csv("ai_hiring_audit_dataset.csv")

print("Dataset Shape:", data.shape)
print(data.head())

# -----------------------------
# 2 Data Preprocessing
# -----------------------------

# Convert categorical columns to numbers
le = LabelEncoder()

data['Job_Category'] = le.fit_transform(data['Job_Category'])
data['Education_Level'] = le.fit_transform(data['Education_Level'])

# Features and Target
X = data[['Job_Category','Years_Experience','Education_Level','Skill_Fit_Score','AI_Score']]
y = data['Final_Decision']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 3 Train Machine Learning Model
# -----------------------------

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# -----------------------------
# 4 Model Evaluation
# -----------------------------

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# 5 AI vs Human Score Comparison
# -----------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(x=data['AI_Score'], y=data['Human_Score'])
plt.title("AI Score vs Human Score")
plt.xlabel("AI Score")
plt.ylabel("Human Score")
plt.show()

# -----------------------------
# 6 Score Divergence Analysis
# -----------------------------

plt.figure(figsize=(8,5))
sns.histplot(data['Score_Divergence'], bins=30, kde=True)
plt.title("Score Divergence Distribution")
plt.show()

# -----------------------------
# 7 Decision Agreement
# -----------------------------

agreement_rate = data['Decision_Agreement'].mean() * 100

print("\nAI-Human Decision Agreement:", round(agreement_rate,2), "%")

# -----------------------------
# 8 Feature Importance
# -----------------------------

importance = model.feature_importances_
features = X.columns

plt.figure(figsize=(8,5))
sns.barplot(x=importance, y=features)
plt.title("Feature Importance")
plt.show()

print("\nProject Completed Successfully!")
