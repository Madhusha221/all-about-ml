
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load('car_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = request.form['age']
    salary = request.form['salary']
    previous_car = request.form['previous_car']
    previous_car_encoded = label_encoder.transform([previous_car])[0]
    input_data = pd.DataFrame({
        'age': [age],
        'salary': [salary],
        'previous_car': [previous_car_encoded]
    })
    prediction = model.predict(input_data)
    return render_template('index.html', prediction=prediction[0])


if __name__ == "__main__":
    app.run(debug=True)
 

