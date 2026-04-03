import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

data = pd.read_csv("project1/Cleaned_data.csv")
pipe = pickle.load(open("project1/RidgeModel.pkl", "rb"))

@app.route("/")
def index():
    locations = sorted(data["location"].unique())
    return render_template("index.html", locations=locations)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        location = request.form.get("location")
        bhk = int(request.form.get("bhk"))
        bath = int(request.form.get("bath"))
        sqft = float(request.form.get("total_sqft"))

        # ---------- VALIDATION ----------
        if bhk <= 0 or bath <= 0 or sqft <= 0:
            return "Invalid input"

        if location not in data["location"].values:
            return "Invalid location"

        input_df = pd.DataFrame(
            [[location, bhk, bath, sqft]],
            columns=["location", "bhk", "bath", "total_sqft"]
        )

        price = pipe.predict(input_df)[0] * 1e5
        price = max(price, 0)   # never negative

        return str(round(price, 2))

    except Exception as e:
        print("Error:", e)
        return "Error"

if __name__ == "__main__":
    app.run(debug=True, port=5001)
