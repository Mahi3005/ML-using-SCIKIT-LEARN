from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report

iris=load_iris()
X=iris.data
y=iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler=StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model=KNeighborsClassifier(n_neighbors=5)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)

print(accuracy_score(y_test,y_pred))
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# 7️⃣ Predict new sample
sample = scaler.transform([[5.1, 3.5, 1.4, 0.2]])
predicted = iris.target_names[model.predict(sample)[0]]
print(f"🌼 Predicted Flower Species for sample: {predicted}")

