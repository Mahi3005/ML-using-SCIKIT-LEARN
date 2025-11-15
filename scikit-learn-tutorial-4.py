##now we are spliting the data into training data and testing data sklearn.model_selection import train_test_split

from sklearn.model_selection import train_test_split

import numpy as np
import pandas as pd

data = {
    'Age': [18, 22, 25, 30, 35, 40, 45, 50],
    'Salary': [15000, 18000, 25000, 30000, 40000, 50000, 60000, 80000],
    'Purchased': [0, 0, 0, 1, 1, 1, 1, 1]
}

df=pd.DataFrame(data)
# Split data
X = df[['Age', 'Salary']]     # features
y = df['Purchased']           # target label


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Training Data:")
print(X_train)
print(y_train)
print("\nTesting Data:")
print(X_test)
print(y_test)