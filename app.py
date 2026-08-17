from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model (pipeline)
model = pickle.load(open("travel_model_classification.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "Age": float(request.form["Age"]),
        "TypeofContact": request.form["TypeofContact"],
        "CityTier": int(request.form["CityTier"]),
        "DurationOfPitch": float(request.form["DurationOfPitch"]),
        "Occupation": request.form["Occupation"],
        "Gender": request.form["Gender"],
        "NumberOfFollowups": float(request.form["NumberOfFollowups"]),
        "ProductPitched": request.form["ProductPitched"],
        "PreferredPropertyStar": float(request.form["PreferredPropertyStar"]),
        "MaritalStatus": request.form["MaritalStatus"],
        "NumberOfTrips": float(request.form["NumberOfTrips"]),
        "Passport": int(request.form["Passport"]),
        "PitchSatisfactionScore": int(request.form["PitchSatisfactionScore"]),
        "OwnCar": int(request.form["OwnCar"]),
        "Designation": request.form["Designation"],
        "MonthlyIncome": float(request.form["MonthlyIncome"]),
        "TotalVisiting": float(request.form["TotalVisiting"])
    }

    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]

    if prediction == 1:
        result = "Customer is likely to buy the travel package ✈️"
    else:
        result = "Customer is NOT likely to buy the travel package"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)