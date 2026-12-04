import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = {
    'House_Area': [
        500, 600, 700, 800, 900,
        1000, 1100, 1200, 1300, 1400,
        1500, 1600, 1700, 1800, 1900
    ],

    'House_Price': [
        20, 25, 30, 35, 40,
        45, 50, 55, 60, 65,
        70, 75, 80, 85, 90
    ]
}

df = pd.DataFrame(data)

plt.scatter(df['House_Area'], df['House_Price'], color='blue')
plt.xlabel('House Area')
plt.ylabel('House Price')
plt.title('House Price vs House Area')
plt.grid(True)
plt.show()

x = df[['House_Area']]
y = df['House_Price']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print("Training data:")
print(x_train_scaled)

print("Testing data:")
print(x_test_scaled)

model = LinearRegression()
model.fit(x_train_scaled, y_train)

y_pred = model.predict(x_test_scaled)

print("Actual Values:")
print(y_test.values)

print("Predicted Values:")
print(y_pred)

mean = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("Mean Absolute Error:", mean)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)

new_house = pd.DataFrame({'House_Area': [1250]})
new_house_scaled = scaler.transform(new_house)
new_house_price = model.predict(new_house_scaled)

print("Predicted Price for New House:")
print(new_house_price)