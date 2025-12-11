import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Load dataset
data = pd.read_csv("Exp8data.csv")
print("Dataset:\n", data, "\n")

# Step 2: Split features and target
X = data[['Hours']]   # Input
y = data['Marks']     # Output

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

# Step 4: Create Linear Regression model
model = LinearRegression()

# Step 5: Train the model
model.fit(X_train, y_train)

# Step 6: Predict test data
y_pred = model.predict(X_test)

# Step 7: Display results
print("Actual Marks   :", list(y_test))
print("Predicted Marks:", list(y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 8: Predict a new sample
new_sample = [[11]]   # 11 hours of study
result = model.predict(new_sample)

print("\nNew Sample [Hours]:", new_sample[0][0])
print("Predicted Marks:", result[0])
