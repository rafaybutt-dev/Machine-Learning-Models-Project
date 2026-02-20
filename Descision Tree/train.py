import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("Salary.csv")

le = LabelEncoder()
df["Education Level"] = le.fit_transform(df["Education Level"])
df["Job Role"] = le.fit_transform(df["Job Role"])
df["Certification"] = le.fit_transform(df["Certification"])

X = df.drop("Salary", axis=1)
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = DecisionTreeClassifier()
model.fit(X_train,y_train)

pred_train = model.predict(X_train) 
pred_test = model.predict(X_test) 

print("Accuracy on trained data: ", accuracy_score(y_train,pred_train))
print("Accuracy on testing data: ", accuracy_score(y_test,pred_test))
