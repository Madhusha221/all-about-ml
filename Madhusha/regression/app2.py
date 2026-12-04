
from flask import Flask, request, render_template
import pandas as pd
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Create Loan Approval Dataset
data = {
    'Income': [
        15000, 18000, 20000, 22000, 25000,
        28000, 30000, 35000, 38000, 40000,
        45000, 48000, 50000, 55000, 60000
    ],

    'Credit_Score': [
        400, 420, 450, 460, 480,
        500, 520, 550, 580, 600,
        620, 650, 680, 700, 750
    ],

    'Loan_Status': [
        0, 0, 0, 0, 0,
        0, 0, 1, 1, 1,
        1, 1, 1, 1, 1
    ]
}

# Convert dataset into DataFrame
df = pd.DataFrame(data)

# Separate input and output variables
X = df[['Income', 'Credit_Score']]
y = df['Loan_Status']

# Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)


# Home Page
@app.route('/')
def index():
    return render_template('index1.html')


# Loan Prediction
@app.route('/predict', methods=['POST'])
def predict():

    try:
        income = float(request.form['income'])
        credit_score = float(request.form['credit_score'])

        # Validate input
        if income < 0 or not 300 <= credit_score <= 850:
            return render_template(
                'index1.html',
                result="Please enter valid financial details."
            )

        # Prepare input data
        input_data = pd.DataFrame(
            [[income, credit_score]],
            columns=['Income', 'Credit_Score']
        )

        # Make prediction
        prediction = model.predict(input_data)

        # Calculate approval probability
        probability = model.predict_proba(input_data)[0][1]

        # Determine loan status
        if prediction[0] == 1:
            result = "Loan Approved"
        else:
            result = "Loan Rejected"

        return render_template(
            'index1.html',
            result=result,
            probability=round(probability * 100, 2)
        )

    except (ValueError, KeyError):
        return render_template(
            'index1.html',
            result="Please enter valid numeric values."
        )


if __name__ == '__main__':
    app.run(debug=True)
