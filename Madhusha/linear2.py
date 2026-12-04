import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data = {
    'Experience': [
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10,
        11, 12, 13, 14, 15,
        16, 17, 18, 19, 20
    ],

    'Salary': [
        25000, 28000, 32000, 35000, 40000,
        42000, 48000, 50000, 55000, 58000,
        62000, 68000, 70000, 75000, 80000,
        82000, 88000, 92000, 95000, 100000
    ]
}
df = pd.DataFrame(data)
x = df[['Experience']]
y = df['Salary']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Predicted Salary:", y_pred)
plt.scatter(x, y, color='blue')
plt.plot(x, model.predict(x), color='red')
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.show()


