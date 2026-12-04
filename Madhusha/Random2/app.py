
from flask import Flask, render_template, request
import pandas as pd
import joblib
from pymongo import MongoClient

app = Flask(__name__)

# Load machine learning model
model = joblib.load("play_model.pkl")

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["PlayDB"]
prediction_collection = db["prediction"]


# Home page
@app.route('/')
def index():
    return render_template('play.html')


# Predict whether playing is possible
@app.route('/predict', methods=['POST'])
def predict():

    weather = request.form['weather']
    temperature = float(request.form['temperature'])
    humidity = float(request.form['humidity'])
    wind = request.form['wind']

    # Prepare input data
    input_data = pd.DataFrame(
        [[weather, temperature, humidity, wind]],
        columns=["Weather", "Temperature", "Humidity", "Wind"]
    )

    # Predict result
    prediction = model.predict(input_data)[0]

    # Save prediction in MongoDB
    prediction_record = {
        "Weather": weather,
        "Temperature": temperature,
        "Humidity": humidity,
        "Wind": wind,
        "Prediction": str(prediction)
    }

    prediction_collection.insert_one(prediction_record)

    # Display result
    if str(prediction).lower() == "yes":
        result = "Yes! Playing is possible."
    else:
        result = "No! Playing is not possible."

    return render_template('play.html', prediction=result)


if __name__ == '__main__':
    app.run(debug=True)
