import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Load dataset
data = pd.read_csv("Exp14data.csv")
print("Dataset:\n", data, "\n")

# Step 2: Split features and target
X = data[['Area_sqft', 'Bedrooms', 'Bathrooms', 'Age_of_House']]
y = data['Price']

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

# Step 8: Predict price for a new house
# Example: 1500 sqft, 3 BHK, 3 bathrooms, 4 years old
new_house = [[1500, 3, 3, 4]]
predicted_price = model.predict(new_house)

print("\nNew House Features [Area, Bed, Bath, Age]:", new_house[0])
print("Predicted House Price:", int(predicted_price[0]))
