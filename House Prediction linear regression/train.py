import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data_set = pd.read_csv("house_prices_dataset.csv")

x = np.array(data_set["square_feet"]).reshape(-1,1)
y = data_set["price"]

plt.scatter(x,y)
plt.xlabel("Sqaure Feet")
plt.ylabel("Price")
plt.show()

x_train , x_test , y_train , y_test = train_test_split(x,y,test_size=0.2)

model = LinearRegression()
model.fit(x_train , y_train)

user = float(input("Enter the SQ feet of house: "))

predict_price = model.predict(np.array([[user]]))

print(f"Predicted price of the house with {user} SQ FT is: {predict_price[0]}$")