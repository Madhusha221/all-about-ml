
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained K-Means model and scaler
model = joblib.load("Kmeans.pkl")
scaler = joblib.load("scaler_encoder.pkl")


# Home page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    # Get input values from HTML form
    age = float(request.form['age'])
    income = float(request.form['income'])
    spending_score = float(request.form['spending_score'])

    # Create customer data
    customer_data = [[age, income, spending_score]]

    # Scale the input data
    customer_scaled = scaler.transform(customer_data)

    # Predict customer cluster
    cluster = model.predict(customer_scaled)[0]

    # Cluster description
    if cluster == 0:
        result = "Cluster 0 - Customer Group 1"
    elif cluster == 1:
        result = "Cluster 1 - Customer Group 2"
    else:
        result = "Cluster 2 - Customer Group 3"

    # Display prediction result
    return render_template(
        'index.html',
        prediction=result,
        age=age,
        income=income,
        spending_score=spending_score
    )


if __name__ == '__main__':
    app.run(debug=True)
