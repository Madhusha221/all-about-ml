
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

data = pd.read_csv("play.csv")

# Input and output
X = data[["Weather", "Temperature", "Humidity", "Wind"]]
y = data["Play"]

# Categorical columns
categorical_columns = ["Weather", "Wind"]

# Numerical columns
numerical_columns = ["Temperature", "Humidity"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=-1), categorical_columns)
    ],
    remainder="passthrough"
)

# Create model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "play_model.pkl")

print("Model trained successfully!")
print("play_model.pkl created successfully!")
