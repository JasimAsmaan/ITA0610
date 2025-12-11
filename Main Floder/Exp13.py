import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Load dataset
data = pd.read_csv("Exp13data.csv")
print("Dataset:\n", data, "\n")

# Step 2: Split features and target
X = data[['Age', 'KM_Driven', 'Engine_CC']]   # Input features
y = data['Price']                             # Target (output)

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Step 4: Create Linear Regression model
model = LinearRegression()

# Step 5: Train the model
model.fit(X_train, y_train)

# Step 6: Predict on test data
y_pred = model.predict(X_test)

# Step 7: Display results
print("Actual Prices   :", list(y_test))
print("Predicted Prices:", list(y_pred))

print("\nMean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 8: Predict price for a new car sample
# Example: Age=3 years, KM=40000, Engine=1400cc
new_car = [[3, 40000, 1400]]
pred_price = model.predict(new_car)

print("\nNew Car Features [Age, KM_Driven, Engine_CC]:", new_car[0])
print("Predicted Car Price:", int(pred_price[0]))
