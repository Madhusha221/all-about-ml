
from flask import Flask, request, render_template
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

data = {
    'Study_Hours': [1, 2, 2, 3, 3, 4, 4, 5,
                    5, 6, 6, 7, 7, 8, 8, 9],

    'Attendance': [40, 45, 50, 55, 60, 50, 65, 60,
                   70, 65, 75, 70, 80, 75, 85, 90],

    'Result': [0, 0, 0, 0, 0, 0, 0, 0,
               1, 1, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

x = df[['Study_Hours', 'Attendance']]
y = df['Result']

model = LogisticRegression()
model.fit(x, y)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    study_hours = float(request.form['study_hours'])
    attendance = float(request.form['attendance'])

    input_data = pd.DataFrame(
        [[study_hours, attendance]],
        columns=['Study_Hours', 'Attendance']
    )

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)[0][1]

    if prediction[0] == 1:
        result = "Pass"
    else:
        result = "Fail"

    return render_template(
        'index.html',
        result=result,
        probability=round(probability * 100, 2)
    )


if __name__ == '__main__':
    app.run(debug=True)
