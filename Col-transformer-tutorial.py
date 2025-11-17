import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


data = pd.DataFrame({
    'age': [25, 30, np.nan, 35, 40],           # Numerical - has missing values
    'salary': [50000, 60000, 70000, np.nan, 90000],  # Numerical - has missing values  
    'city': ['New York', 'London', 'Paris', 'Tokyo', 'London'],  # Categorical
    'gender': ['M', 'F', 'F', 'M', 'F'],       # Categorical
    'purchases': [1200, 800, 1500, 2000, 750]  # Numerical - no missing values
})

print(data)
print(data.dtypes)

#for numerical columns missing value

numerical_transformer=Pipeline([
  ('imputer',SimpleImputer(strategy='median')),
  ('scaler',StandardScaler())
])

#for categorical data

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),  # Fill missing with most common
    ('onehot', OneHotEncoder(drop='first'))               # Convert to numbers
])

# For numerical columns without missing values
simple_numerical_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())  # Just scale them
])


# Define which columns go to which transformer
preprocessor = ColumnTransformer(
    transformers=[
        # (name, transformer, columns)
        ('num_with_missing', numerical_transformer, ['age', 'salary']),
        ('cat', categorical_transformer, ['city', 'gender']),
        ('num_complete', simple_numerical_transformer, ['purchases'])
    ],
    remainder='drop'  # What to do with columns not specified: 'drop' or 'passthrough'
)


print("Column Transformer created!")
print(f"Number of transformers: {len(preprocessor.transformers)}")


preprocessor.fit(data)

transformed_data=preprocessor.transform(data)

print("\nTransformed Data Shape:", transformed_data.shape)
print("Transformed Data (as array):")
print(transformed_data)