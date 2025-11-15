##here we are using sklearn.imputer.simpleimputer


from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd

data={
  "Marks": [90, np.nan, 75, 80, np.nan],
  "Subject": ["Math", "Science", "Math", "Science", "Math"]
}

df=pd.DataFrame(data)
# print(df)

imputer=SimpleImputer(strategy='median')
df['Marks']=imputer.fit_transform(df[['Marks']])

print(df)