#here we are going to encode the catagorical data using sklearn.preprocessing import labelEncoder and onehotencoder


from sklearn.preprocessing import LabelEncoder,OneHotEncoder
import numpy as np 
import pandas as pd

data = {"City": ["Rajkot", "Ahmedabad", "Surat", "Rajkot"]}

df=pd.DataFrame(data)

encoder=OneHotEncoder(sparse=False)

encoded=encoder.fit_transform(df[['City']])

onehot_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(["City"]))
print(onehot_df)
