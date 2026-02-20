import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("students.csv")

X = data.drop(columns='Result')   
y = data['Result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

x_test_pred = model.predict(X_test)
x_train_pred = model.predict (X_train)
acc_test = accuracy_score(y_test, x_test_pred)
acc_train =accuracy_score(y_train,x_train_pred)
print("Accuracy on training data:", acc_train)
print("Accuracy on testing data:", acc_test)
print("\nClassification Report of testing data:\n", classification_report(y_test, x_test_pred))
print("\nClassification Report of training data:\n", classification_report(y_train, x_train_pred))