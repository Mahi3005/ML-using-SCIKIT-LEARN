import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# 1️⃣ Dataset
data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Sleep_Hours': [9, 8, 8, 6, 6, 6, 5, 5, 4, 3],
    'Passed': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
}

df=pd.DataFrame(data)

X=df[['Hours_Studied','Sleep_Hours']]
y=df[['Passed']]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=DecisionTreeClassifier(criterion='entropy',random_state=42)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📄 Classification Report:\n", classification_report(y_test, y_pred))

plt.figure(figsize=(10,6))
plot_tree(model, feature_names=['Hours_Studied', 'Sleep_Hours'], class_names=['Fail','Pass'], filled=True)
plt.show()
