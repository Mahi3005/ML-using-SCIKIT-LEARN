# 🌸 Naive Bayes Example (GaussianNB with Iris Dataset)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# 2️⃣ Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3️⃣ Create and train model
model = GaussianNB()
model.fit(X_train, y_train)

# 4️⃣ Predict
y_pred = model.predict(X_test)

# 5️⃣ Evaluate
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

# 6️⃣ Predict new sample
sample = [[5.1, 3.5, 1.4, 0.2]]
predicted = iris.target_names[model.predict(sample)[0]]
print(f"🌼 Predicted Flower Species for {sample}: {predicted}")
