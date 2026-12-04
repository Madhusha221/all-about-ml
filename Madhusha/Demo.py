import numpy as np
import pandas as pd

# Creating a 2D array
marks = np.array([
    [75, 80, 65],
    [90, 85, 70]
])

print("2D Array:")
print(marks)

print("\nArray information")
print("Dimensions:", marks.ndim)
print("Data type:", marks.dtype)
print("Size:", marks.size)
print("Shape:", marks.shape)

# Addition of two numbers
a = 10
b = 20
print("\nAddition of two numbers:", a + b)

# Mathematical operations
print("\nMathematical operations")
print("Sum:", np.sum(marks))
print("Average:", np.mean(marks))
print("Zeros:\n", np.zeros((2, 3)))
print("Ones:\n", np.ones((2, 3)))

# Addition of two 2D arrays
arr1 = np.array([
    [10, 20, 30],
    [40, 50, 60]
])
arr2 = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print("\nAddition of two 2D arrays:")
#print(arr1 + arr2)
print (arr2)
print(arr2[0,0])
print(arr2[1,1])
print(arr2[1,2])
values=np.array([20,40,60,80,100])
#print(values > 60)
print(values[values > 60])
print(values[values < 60])
print("transpose array:")
print(arr2.T)
departments=np.array(["IT","HR","Finance","Sales","IT","HR","Finance",])
print(np.unique(departments))
print(arr1+arr2)
print(np.concatenate((arr1,arr2),axis=0))
