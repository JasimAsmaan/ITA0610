import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load dataset
df = pd.read_csv("Exp11data.csv")
print("Dataset:\n", df, "\n")

# Step 2: Split features and target
X = df[['Age', 'Income', 'LoanAmount', 'ExistingDebt']]
y = df['CreditScoreClass']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Step 4: Create Logistic Regression model (multi-class)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 5: Predict on test data
y_pred = model.predict(X_test)

# Step 6: Display results
print("Actual Classes   :", list(y_test))
print("Predicted Classes:", list(y_pred))
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 7: Predict a new sample
# Example: Age=34, Income=40000, LoanAmount=7500, ExistingDebt=3000
new_sample = [[34, 40000, 7500, 3000]]
new_pred = model.predict(new_sample)

print("\nNew Sample:", new_sample[0])
print("Predicted Credit Score Class:", new_pred[0])
