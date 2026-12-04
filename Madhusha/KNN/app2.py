from flask import Flask, request, render_template
import pandas as pd
import joblib

app = Flask(__name__)
knn = joblib.load('knn_model.pkl')
scaler = joblib.load('scaler.pkl')
model_columns = joblib.load('model_columns.pkl')

@app.route("/")
def home():
    return render_template("home2.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get values from the HTML form
    age = float(request.form["age"])
    salary = float(request.form["salary"])
    occupation = request.form["occupation"]
    city = request.form["city"]
    owns_car = request.form["owns_car"]

    input_data = pd.DataFrame([{
        'Age': age,
        'Salary': salary,
        'Occupation': occupation,
        'City': city,
        'Owns_Car': owns_car
    }])

    input_encoded = pd.get_dummies(input_data)
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)
    input_scaled = scaler.transform(input_encoded)
    prediction = knn.predict(input_scaled)
    return render_template("home2.html", prediction=prediction[0])
if __name__ == "__main__":
    app.run(debug=True)
