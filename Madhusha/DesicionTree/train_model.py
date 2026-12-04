import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

from pymongo import MongoClient
client = MongoClient("mongodb://localhost:27017")

db = client["CarDB"]
collection = db["customers"]
records=list(collection.find())
df = pd.DataFrame(records)

df = df.drop(columns=['_id','customer'])
encoder = LabelEncoder()
df['previous_car'] = encoder.fit_transform(df['previous_car'])

x= df.drop(columns=['purchase'])
y= df['purchase']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(criterion='entropy', random_state=42,max_depth=3)
model.fit(x_train, y_train)

joblib.dump(model, 'car_model.pkl')
joblib.dump(encoder, 'label_encoder.pkl')

print("Model and encoder saved successfully.")




