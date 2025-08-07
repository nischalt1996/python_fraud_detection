import pandas as pd
import numpy as np
from pyod.models.auto_encoder import AutoEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# Loading the credit card dataset
dataSet = pd.read_csv('creditcard.csv')
print("Dataset Shape:", dataSet.shape)

# Checking the class distribution
print("Class Distribution:\n", dataSet['Class'].value_counts())

# Splitting the features and target
X = dataSet.drop(columns=['Class'])
y = dataSet['Class']

# Normalizing the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Splitting into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# Training the AutoEncoder from PyOD
clf = AutoEncoder(hidden_neurons=[20, 10, 10, 20], epochs=30, contamination=0.01, verbose=1)
clf.fit(X_train)

# Making predictions on test data
y_test_scores = clf.decision_function(X_test)
y_test_pred = clf.predict(X_test)

# Evaluation of the results
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))