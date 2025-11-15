from sklearn.datasets import load_iris
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report

iris=load_iris()
X=iris.data
y=iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,test_size=0.2)

model=SVC(kernel='rbf', C=1.0, gamma='scale')
model.fit(X_train,y_train)

y_pred=model.predict(X_test)


print(accuracy_score(y_test,y_pred))

sample = [[5.1, 3.5, 1.4, 0.2]]
predicted = iris.target_names[model.predict(sample)[0]]
print(f"🌼 Predicted Flower Species for {sample}: {predicted}")