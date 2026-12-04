import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
data = {
    'Product_Price': [
        10, 20, 30, 40, 50,
        60, 70, 80, 90, 100,
        110, 120, 130, 140, 150
    ],

    'Units_Sold': [
        110, 180, 250, 310, 360,
        400, 430, 440, 430, 400,
        360, 310, 250, 180, 110
    ]
}

df = pd.DataFrame(data)

x = df[["Product_Price"]]
y = df["Units_Sold"]

poly = PolynomialFeatures(degree=2)
x_poly = poly.fit_transform(x)

model = LinearRegression()
model.fit(x_poly, y)
y_pred = model.predict(x_poly)

x_curve=pd.DataFrame({'Product_Price': np.linspace(10, 150, 100)})

x_curve_poly = poly.transform(x_curve)
y_curve = model.predict(x_curve_poly)
plt.scatter(x,y, color='blue',label='Data Points')

plt.plot(x_curve, y_curve, color='red', label='Polynomial Regression Curve')
plt.xlabel("Product Price")
plt.ylabel("Units Sold")
plt.title("Polynomial Regression: Product Price vs Units Sold")
plt.legend()
plt.grid(True)
plt.show()



