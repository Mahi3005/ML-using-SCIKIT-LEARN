import pandas as pd
import numpy as np

# ##first we will create a pandas series

# data=[10,20,30,40,40]
# data1={
#   "maths":90,
#   "science":89,
#   "english":78

# }

# s=pd.Series(data)
# s1=pd.Series(data1)
# arr=np.array([1,2,3,4,5])
# numpy_array_series=pd.Series(arr)

# custom=pd.Series([90,80,70],index=["maths","science","english"])
# # print(numpy_array_series)
# # print(s1)
# # print(s)
# # print(custom)
# print(s.max())
# print(s.mean())

# data = {
#     "Name": ["Dhruv", "Raj", "Simran", "Aman"],
#     "Age": [20, 21, 19, 22],
#     "Marks": [85, 90, 88, 92]
# }

# arr=np.array([[3,2,1],[8,9,0]])

# frames=pd.DataFrame(data)
# df=pd.DataFrame(arr,columns=['A','B','C'])

# print(frames)
# print(df.shape)
# print(df.describe)


data = {
    "Department": ["IT", "HR", "Finance", "IT", "Finance"],
    "Salary": [50000, 40000, 60000, 55000, 70000],
    "Experience": [2, 3, 5, 4, 6]
}

df = pd.DataFrame(data)
grouped = df.groupby("Department")
print(df)

# print(df["Salary"].sum())     # total salary
# print(df["Experience"].mean())# average experience
# print(df.describe())          # summary statistics

print(grouped["Salary"].mean())   # avg salary per department
print(grouped["Experience"].sum())# total exp per department

df.to_csv("output.csv",index=False)