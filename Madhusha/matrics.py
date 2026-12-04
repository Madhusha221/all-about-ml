import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

data = {
    'Study_Hours': [
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10,
        11, 12, 13, 14, 15
    ],

    'Marks': [
        20, 25, 30, 35, 40,
        45, 50, 55, 60, 65,
        70, 75, 80, 85, 90
    ]
}
df = pd.DataFrame(data)
x = df[['Study_Hours']]
y = df['Marks']
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("actual value:")
print(y_test.values)
print("predicted value:")
print(y_pred)
mean = absolute_error = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print("Mean Absolute Error:", mean)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
