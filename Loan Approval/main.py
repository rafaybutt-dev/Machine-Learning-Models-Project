import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

loan_data = pd.read_csv('loan_approval_dataset.csv')
loan_data.columns = loan_data.columns.str.strip()   

x = loan_data.drop(columns= 'loan_status')
y = loan_data['loan_status']

x = pd.get_dummies(x)

x_train , x_test , y_train , y_test = train_test_split(x , y, test_size = 0.2)

model = LogisticRegression()

model.fit(x_train , y_train)

x_train_prediction = model.predict(x_train)

training_data_accuracy = accuracy_score(y_train , x_train_prediction)

print("Accuracy on training data : " , training_data_accuracy)

x_test_prediction = model.predict(x_test)

test_data_accuracy = accuracy_score(y_test ,x_test_prediction )

print("Accuracy on testing data: " , test_data_accuracy)

