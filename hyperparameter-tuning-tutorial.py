#there are 2 methods here gridview search CV and Randomized search CV where CV stands for Cross validation

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

mean1 = 55
std_dev1 = 10
num_samples = 500

column1_numbers = np.random.normal(mean1, std_dev1, num_samples)
column1_numbers = np.clip(column1_numbers, 30, 120)
column1_numbers = np.round(column1_numbers).astype(int)

mean2 = 18
std_dev2 = 3

column2_numbers = np.random.normal(mean2, std_dev2, num_samples)
column2_numbers = np.clip(column2_numbers, 12, 26)
column2_numbers = np.round(column2_numbers).astype(int)

column3_numbers = np.random.randint(2, size=num_samples)
column3_numbers[column1_numbers > mean1] = 1

data = {'Miles_Per_week': column1_numbers,
        'Farthest_run': column2_numbers,
        'Qualified_Boston_Marathon': column3_numbers}

df = pd.DataFrame(data)

print(df.head())

X=df.iloc[:,0:2]
y=df.iloc[:,2]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=26)

rf=RandomForestClassifier()

##from here the hyper parameter tuning starts

param_grid = [{
    'n_estimators': [500, 1000, 1500],
 #   'criterion': ['entropy', 'gini'],
    'min_samples_split': [5,10, 15],
    'min_samples_leaf': [1, 2, 4]#,
 #   'max_depth': [10, 20, 30]
}]

grid_search = GridSearchCV(rf, param_grid, cv=2, scoring='accuracy', return_train_score = True, n_jobs=-1) #, verbose=10)

grid_search.fit(X_train,y_train)


