#Despite the name, Logistic Regression is not for regression tasks — it’s actually a classification algorithm used to predict categorical outcomes like: Yes / No

#It predicts probabilities and then converts them into class labels (0 or 1).

from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Passed': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
}
df = pd.DataFrame(data)

X=df[['Hours_Studied']]
y=df[['Passed']]

X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,test_size=0.2)

model=LogisticRegression()

model.fit(X_train, y_train)

y_pred=model.predict(X_test)


print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📄 Classification Report:\n", classification_report(y_test, y_pred))

