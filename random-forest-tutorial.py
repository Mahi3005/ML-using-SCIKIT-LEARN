from sklearn.datasets import load_iris
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report

iris_data=load_iris()
X=iris_data.data
y=iris_data.target

X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,train_size=0.2)

model=RandomForestClassifier(n_estimators=100,random_state=42)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)

print(accuracy_score(y_test,y_pred))

sample = [[5.1, 3.5, 1.4, 0.2]]  # Sepal & Petal measurements
predicted_class = iris_data.target_names[model.predict(sample)[0]]
print(f"🌼 Predicted Flower Species for {sample}: {predicted_class}")