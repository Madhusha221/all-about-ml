from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

knn = joblib.load('knn_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict", methods=["POST"])
def predict():
    weight = float(request.form["weight"])
    color_score = float(request.form["color_score"])
    firmness = float(request.form["firmness"])
    sugar_brix = float(request.form["sugar_brix"])

    input_data = pd.DataFrame([{
        'Weight': weight,
        'Color_Score': color_score,
        'Firmness': firmness,
        'Sugar_Brix': sugar_brix
    }])

    input_scaled = scaler.transform(input_data)
    prediction = knn.predict(input_scaled)

    return render_template("home.html", prediction=prediction[0])

if __name__ == "__main__":
    app.run(debug=True)
