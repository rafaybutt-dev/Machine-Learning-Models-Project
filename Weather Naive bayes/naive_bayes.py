import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB

df = pd.read_csv("new_dataset.csv")

outlook_at = LabelEncoder()
temp_at = LabelEncoder()
hum_at = LabelEncoder()
win_at = LabelEncoder()

inputs = df.drop('Play' , axis='columns')
target = df['Play']

inputs['outlook_n'] = outlook_at.fit_transform(inputs['Outlook'])
inputs['Temp_n'] = temp_at.fit_transform(inputs['Temp'])
inputs['Humidity_n'] = hum_at.fit_transform(inputs['Humidity'])
inputs['win_n'] = win_at.fit_transform(inputs['Windy'])

inputs_n = inputs.drop(['Outlook', 'Temp' , 'Humidity' , 'Windy'] , axis= 'columns')

classifier = GaussianNB()
classifier.fit(inputs_n , target)
classifier.score(inputs_n, target)

new_data = pd.DataFrame([[1, 1, 0, 0]], columns=['outlook_n', 'Temp_n', 'Humidity_n', 'win_n'])

prediction = classifier.predict(new_data)

print("Accuracy to play: ",prediction)