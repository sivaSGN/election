import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv("election_intermediate.csv")

# Feature Engineering
total_votes = data["BJP_votes"] + data["INC_votes"] + data["DMK_votes"] + data["AAP_votes"]

data["BJP_share"] = data["BJP_votes"] / total_votes
data["INC_share"] = data["INC_votes"] / total_votes
data["DMK_share"] = data["DMK_votes"] / total_votes
data["AAP_share"] = data["AAP_votes"] / total_votes

# Encode categorical columns
encoder = LabelEncoder()
data["Prev_Winner"] = encoder.fit_transform(data["Prev_Winner"])
data["Winner"] = encoder.fit_transform(data["Winner"])

# Features and target
X = data.drop("Winner", axis=1)
y = data["Winner"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Results
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))