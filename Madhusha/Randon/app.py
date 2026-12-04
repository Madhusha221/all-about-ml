
from flask import Flask, render_template, request
import pandas as pd
import joblib
from pymongo import MongoClient

app = Flask(__name__)

# Load machine learning model
model = joblib.load("flight_model.pkl")

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["FlightDB"]
prediction_collection = db["prediction"]


# Home page
@app.route('/')
def index():
    return render_template('flight.html')


# Predict flight delay
@app.route('/predict', methods=['POST'])
def predict():

    airline = request.form['airline']
    distance = float(request.form['distance'])
    weather = request.form['weather']
    traffic = request.form['traffic']

    # Prepare input data
    input_data = pd.DataFrame(
        [[airline, distance, weather, traffic]],
        columns=["Airline", "Distance", "Weather", "Traffic"]
    )

    # Predict result
    prediction = model.predict(input_data)[0]

    # Save prediction in MongoDB
    prediction_record = {
        "Airline": airline,
        "Distance": distance,
        "Weather": weather,
        "Traffic": traffic,
        "Prediction": str(prediction)
    }

    prediction_collection.insert_one(prediction_record)

    # Display result
    if str(prediction).lower() == "yes":
        result = "Flight is likely to be delayed"
    else:
        result = "Flight is unlikely to be delayed"

    return render_template('flight.html', prediction=result)


if __name__ == '__main__':
    app.run(debug=True)
