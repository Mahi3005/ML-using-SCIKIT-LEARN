#Linear Regression is the simplest and most widely used Machine Learning algorithm used for predicting continuous values.
#It tries to find the best straight line that fits the data points.
#That line is called the Regression Line, and it’s represented as:
# y=mx+c

# Where:

# y → predicted value (output)

# x → input feature

# m → slope (how much y changes when x changes)

# c → intercept (where line crosses y-axis)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'Experience (Years)': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary ($)': [30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000, 70000, 75000]
}


df=pd.DataFrame(data)

# 2️⃣ Step: Split into features (X) and target (y)
X = df[['Experience (Years)']]
y = df['Salary ($)']

# 3️⃣ Step: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4️⃣ Step: Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5️⃣ Step: Predict on test data
y_pred = model.predict(X_test)

# 6️⃣ Step: Evaluate performance
print("📏 Coefficient (m):", model.coef_[0])
print("📍 Intercept (c):", model.intercept_)
print("✅ R² Score:", r2_score(y_test, y_pred))
print("❌ Mean Squared Error:", mean_squared_error(y_test, y_pred))