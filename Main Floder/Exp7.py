import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1: Load dataset (your file name)
data = pd.read_csv("Exp7data.csv")
print("Dataset:\n", data, "\n")

# Step 2: Split features and target
X = data[['Age', 'Income', 'CreditScore']]
y = data['Approved']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

# Step 4: Create Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Predict test data
y_pred = model.predict(X_test)

# Step 6: Display results
print("Actual   :", list(y_test))
print("Predicted:", list(y_pred))
print("Accuracy :", accuracy_score(y_test, y_pred))

# Step 7: Predict a new sample
new_sample = [[29, 36000, 690]]
result = model.predict(new_sample)

print("\nNew Sample:", new_sample[0])
print("Predicted Approval:", result[0])
