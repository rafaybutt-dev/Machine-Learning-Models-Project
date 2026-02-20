import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.DataFrame({
    'study_hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'attendance': [40, 50, 60, 70, 80, 85, 90, 95, 98, 100],
    'sleep_hours': [5, 6, 6, 7, 7, 8, 8, 9, 8, 7],
    'pass_fail': ['Fail', 'Fail', 'Fail', 'Pass', 'Pass', 'Pass', 'Pass', 'Pass', 'Pass', 'Pass']
})

data['pass_fail'] = data['pass_fail'].map({'Pass':1, 'Fail':0})

x = data.drop(columns="pass_fail")
y = data['pass_fail']

x_train , x_test , y_train ,y_test = train_test_split( x , y , test_size=0.2)

model = LogisticRegression()

model.fit(x_train , y_train)

train_predict = model.predict(x_train)
test_predict = model.predict(x_test)

print("Accuracy on trained data: " , accuracy_score(y_train , train_predict))
print("Accuracy on test data: " , accuracy_score(y_test ,test_predict))

study_hours = float(input("Enter your study hours: "))
attendance = float(input("Enter your attendance percentage: "))
sleep_hours = float(input("Enter your sleep hours: "))

user_data = pd.DataFrame({
    'study_hours' : [study_hours],
    'attendance' : [attendance],
    'sleep_hours': [sleep_hours]
})

prediction = model.predict(user_data)

if prediction[0] == 1:
    print("You can pass the exam")
else:
    print("You are likely to fail")    