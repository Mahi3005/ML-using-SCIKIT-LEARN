import pandas as pd
import numpy as np

data = {
    "Name": ["Dhruv", "Raj", "Simran", "Aman"],
    "Age": [20, 21, 19, 22],
    "maths":[90,80,70,80],
    "science":[90,70,56,79],
    "english":[80,70,90,70]
}

df=pd.DataFrame(data)
print(df)

df["average"] = df[["maths", "science", "english"]].mean(axis=1)
print(df)
print(df[["Name", "average"]])