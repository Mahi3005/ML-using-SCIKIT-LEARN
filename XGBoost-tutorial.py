# Import necessary libraries
import xgboost as xgb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Load the Iris dataset (it's like a toy dataset of 3 flower types)
iris = load_iris()
X = iris.data  # Features: measurements of the flowers
y = iris.target  # Target: which type of flower (0, 1, or 2)

# Let's see what our data looks like
print("Feature names:", iris.feature_names)
print("Target names:", iris.target_names)
print("First 5 rows of data:")
print(pd.DataFrame(X, columns=iris.feature_names).head())

# Split data into training and testing sets
# We'll use 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train our XGBoost model
# It's like creating our team of "friends" from the playroom story
model = xgb.XGBClassifier(
    n_estimators=100,  # Number of "friends" in our team
    max_depth=3,       # How complex each friend's thinking can be
    learning_rate=0.1, # How much each friend learns from previous mistakes
    random_state=42
)

# Train the model (teach our team how to recognize flowers)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# See how accurate our model is
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2f} ({accuracy*100:.1f}%)")

# Let's see some actual predictions vs real values
print("\nSample predictions:")
print("Actual:    ", y_test[:10])
print("Predicted: ", y_pred[:10])

# We can also predict a single new flower
# Let's say we have a new flower with these measurements:
new_flower = [[5.1, 3.5, 1.4, 0.2]]  # sepal length, sepal width, petal length, petal width
prediction = model.predict(new_flower)
probability = model.predict_proba(new_flower)

print(f"\nNew flower prediction: {iris.target_names[prediction[0]]}")
print("Probabilities for each class:")
for i, class_name in enumerate(iris.target_names):
    print(f"  {class_name}: {probability[0][i]:.3f}")