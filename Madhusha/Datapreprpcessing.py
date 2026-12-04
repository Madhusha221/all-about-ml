import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split

employee_data = {
    'Employee_ID': [101, 102, 103, 104, 105, 106, 107, 108, 108],
    'Name': ['Amit', 'Priya', 'Rahul', 'Sneha', 'Kiran', 'Anu', 'Raj', 'Meena', 'Meena'],
    'Age': [25, 30, np.nan, 28, 35, 40, 38, 32, 32],
    'Gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Female'],
    'Department': ['IT', 'HR', 'it', 'Finance', 'HR', 'IT', 'Finance', 'IT', 'IT'],
    'Salary': [30000, 45000, 35000, np.nan, 50000, 60000, 55000, 40000, 40000]
}

df1 = pd.DataFrame(employee_data)
print("Employee Data:")
print(df1)

# ("\nMissing values before cleaning:")
# prprintint(df1.isnull().sum())
# print("\nTotal missing values:")
# print(df1.isnull().sum().sum())
# print("\nRows containing missing values:")
# print(df1[df1.isnull().any(axis=1)])
# print("\nPositions of missing values:")
# print(np.where(df1.isnull())
print(df1)
df1["age"]=df1["Age"].fillna(df1["Age"].mean())
df1["salary"]=df1["Salary"].fillna(df1["Salary"].mean())
print(df1.duplicated().sum())
df1=df1.drop_duplicates()
print(df1)
df1["Department"]=df1["Department"].str.upper()

performance_data = {
    'Employee_ID': [101, 102, 103, 104, 105, 106, 107, 108],
    'Experience': [2, 5, 3, 4, 8, 10, 7, 6],
    'Performance_Score': [75, 85, 80, 90, 88, 95, 70, 82]
}
df2 = pd.DataFrame(performance_data)
df=pd.merge(df1,df2,on="Employee_ID")
print(df2)
le=LabelEncoder()
df["Gender"]=le.fit_transform(df["Gender"])
print(df["Gender"])
le=LabelEncoder()
# df["Department"]=le.fit_transform(df["Department"])
# print(df["Department"])
df=pd.get_dummies(df,columns=["Department"],dtype=int)
scaler=MinMaxScaler()
df[["Age","Salary","Experience"]]=scaler.fit_transform(df[["Age","Salary","Experience"]])
print(df)
minmax_scaler=MinMaxScaler()
df[[ "Performance_Score" ]]=minmax_scaler.fit_transform(df[["Performance_Score"]])
print(df[["Performance_Score"]])
df1 = df1.drop(columns=['Employee_ID', 'Name'])
print(df1)
x=df.drop(columns=["Performance_Score"])
y=df["Performance_Score"]
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)


data = {
    "CustomerID": [1, 2, 3, 4, 5],
    "Name": ["A", "B", "C", "D", "E"],
    "Age": [25, np.nan, 30, 22, np.nan],
    "Gender": ["Male", np.nan, "Female", "Male", "Female"],
    "Purchased": ["Yes", "No", "Yes", "No", "Yes"],
    "Salary": [50000, 60000, None, 52000, 58000]
}
df3 = pd.DataFrame(data)
#handle missing values
df3["Age"]=df3["Age"].fillna(df3["Age"].mean())
df3["Salary"]=df3["Salary"].fillna(df3["Salary"].mean())
df3["Gender"]=df3["Gender"].fillna(df3["Gender"].mode()[0])
print(df3.duplicated().sum())

extra_data = {
    "CustomerID": [1, 2, 3, 4, 5],
    "City": ["Chennai", "Bangalore", "Hyderabad", "Delhi", "Mumbai"]
}
df4 = pd.DataFrame(extra_data)

df3 = pd.merge(df3, df4, on="CustomerID", how="inner")

print(df3)

# Transformation

le = LabelEncoder()
df3["Gender"] = le.fit_transform(df3["Gender"])
df3["Purchased"] = le.fit_transform(df3["Purchased"])
scaler = StandardScaler()
df3[["Age", "Salary"]] = scaler.fit_transform(df3[["Age", "Salary"]])
print(df3)
df3 = df3.drop(columns=["CustomerID", "Name"])
print(df3)







