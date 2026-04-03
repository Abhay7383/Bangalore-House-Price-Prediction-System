import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Cleaned_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "RidgeModel.pkl")

data = pd.read_csv(DATA_PATH)

if "Unnamed: 0" in data.columns:
    data.drop(columns=["Unnamed: 0"], inplace=True)

# REMOVE INVALID ROWS
data = data[
    (data["bhk"] > 0) &
    (data["bath"] > 0) &
    (data["total_sqft"] > 0) &
    (data["price"] > 0)
]

X = data.drop("price", axis=1)
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

cat_cols = X.select_dtypes(include="object").columns
num_cols = X.select_dtypes(exclude="object").columns

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols)
])

pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", Ridge(alpha=1.0))
])

pipe.fit(X_train, y_train)

print("R2 score:", r2_score(y_test, pipe.predict(X_test)))

with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipe, f)

print("Model saved successfully")
