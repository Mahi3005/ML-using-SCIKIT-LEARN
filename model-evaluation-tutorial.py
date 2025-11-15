import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

# 1️⃣ Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

print("🔍 DATASET INFORMATION")
print(f"Dataset shape: {X.shape}")
print(f"Target names: {data.target_names}")
print(f"Feature names: {data.feature_names[:5]}...")  # First 5 features
print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")
print(f"Malignant (0): {sum(y == 0)} samples")
print(f"Benign (1): {sum(y == 1)} samples")
print("-" * 50)

# 2️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("📊 TRAIN-TEST SPLIT DETAILS")
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")
print(f"Training samples: {len(y_train)}")
print(f"Testing samples: {len(y_test)}")
print(f"Training class distribution: {pd.Series(y_train).value_counts().to_dict()}")
print(f"Testing class distribution: {pd.Series(y_test).value_counts().to_dict()}")
print("-" * 50)

# 3️⃣ Train Logistic Regression Model
print("🤖 TRAINING LOGISTIC REGRESSION MODEL")
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
print("✅ Model training completed!")
print(f"Model coefficients shape: {model.coef_.shape}")
print(f"Model intercept: {model.intercept_}")
print("-" * 50)

# 4️⃣ Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]   # For ROC

print("📈 PREDICTION RESULTS")
print(f"First 10 actual values:      {y_test[:10]}")
print(f"First 10 predicted values:   {y_pred[:10]}")
print(f"First 10 probability scores: {y_prob[:10].round(3)}")
print("-" * 50)

# 5️⃣ Model Evaluation
print("🎯 MODEL PERFORMANCE METRICS")
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n📊 CONFUSION MATRIX")
print(f"True Negatives (TN): {cm[0,0]}")
print(f"False Positives (FP): {cm[0,1]}")
print(f"False Negatives (FN): {cm[1,0]}")
print(f"True Positives (TP): {cm[1,1]}")

# Detailed Classification Report
print("\n📋 DETAILED CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# ROC Curve Metrics
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
print(f"\n📊 ROC-AUC SCORE: {roc_auc:.4f}")

# 6️⃣ Additional Insights
print("\n💡 ADDITIONAL INSIGHTS")
print(f"Probability range: [{y_prob.min():.3f}, {y_prob.max():.3f}]")
print(f"Mean prediction probability: {y_prob.mean():.3f}")

# Check misclassifications
misclassified = (y_test != y_pred).sum()
print(f"Misclassified samples: {misclassified}/{len(y_test)} ({misclassified/len(y_test)*100:.2f}%)")

print("\n" + "="*50)
print("✅ ANALYSIS COMPLETE!")