
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from pymongo import MongoClient

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")

db = client["CustomerDB"]
collection = db["customers"]

# Fetch data from MongoDB
records = list(collection.find({}, {"_id": 0}))

# Print the data
print("Customer Data:")
print(records)

# Load the data into DataFrame
df = pd.DataFrame(records)

print("\nCustomer DataFrame:")
print(df)

# Split X values
X = df[["Age", "Annual_Income", "Spending_Score"]]

# Split the data into training and testing
X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

# Scale the values
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create the K-Means model
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train the model
model.fit(X_train_scaled)

# Predict clusters
train_cluster = model.predict(X_train_scaled)
test_cluster = model.predict(X_test_scaled)

# Testing results
test_results = X_test.copy()
test_results["Cluster"] = test_cluster

print("\nTesting Customer Segmentation:")
print(test_results)

# Training results
train_results = X_train.copy()
train_results["Cluster"] = train_cluster

print("\nTraining Customer Segmentation:")
print(train_results)

# Save the model and scaler
joblib.dump(model, "Kmeans.pkl")
joblib.dump(scaler, "scaler_encoder.pkl")

print("\nK-Means model trained successfully!")
print("Model saved as Kmeans.pkl")
print("Scaler saved as scaler_encoder.pkl")

# Close MongoDB connection
client.close()
