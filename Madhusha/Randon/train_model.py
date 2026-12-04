
import pandas as pd
import joblib

from pymongo import MongoClient

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")

db = client["FlightDB"]
collection = db["flights"]


# Fetch data from MongoDB
data = list(collection.find({}, {"_id": 0}))

# Convert data into DataFrame
df = pd.DataFrame(data)

print("Flight Dataset:")
print(df)


# Check dataset
if df.empty:
    raise ValueError("No flight data found in MongoDB!")

required_columns = ["Airline", "Distance", "Weather", "Traffic", "Delay"]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Dataset is missing required columns!")

df = df.dropna(subset=required_columns)

if len(df) < 5:
    raise ValueError("Not enough records to train the model!")

# Input and output
X = df[["Airline", "Distance", "Weather", "Traffic"]]
y = df["Delay"]


# Categorical and numerical columns
categorical_columns = ["Airline", "Weather", "Traffic"]
numeric_columns = ["Distance"]


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns),

        ("num", "passthrough", numeric_columns)
    ]
)


# Random Forest Classifier
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Create ML Pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf)
    ]
)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Train model
model.fit(X_train, y_train)


# Test model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")


# Save trained model
joblib.dump(model, "flight_model.pkl")

print("Model saved successfully as flight_model.pkl")


# Close MongoDB connection
client.close()
