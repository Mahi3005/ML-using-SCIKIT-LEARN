##now we are learning about the feature scalling in ML scikit learn sklearn.preprocessing import StandarScaler , MinMaxScaler

##there are 2 types of scalling stardard scalling (standardScaler) and normalization scalling (minmaxscaler)

from sklearn.preprocessing import StandardScaler , MinMaxScaler

import numpy as np
import pandas as pd

df = pd.DataFrame({
    "Age": [18, 25, 35, 50],
    "Salary": [15000, 25000, 40000, 60000]
})

#standardization have a mean of 0 and range of (-3,3)  

scaler = StandardScaler()
scaled_data=scaler.fit_transform(df)
print(scaled_data)

#normalization  ranges from (0-1)

normal=MinMaxScaler()
normal_data=normal.fit_transform(df)
print(normal_data)