import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Load dataset
data = pd.read_csv("Exp9data.csv")
print("Dataset:\n", data, "\n")

X = data[['X']]
y = data['Y']

# Step 2: Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

# ------------------- LINEAR REGRESSION -------------------

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
lin_pred = lin_model.predict(X_test)

print("----- Linear Regression -----")
print("Predicted:", lin_pred)
print("MSE:", mean_squared_error(y_test, lin_pred))
print("R2 Score:", r2_score(y_test, lin_pred))

# ---------------- POLYNOMIAL REGRESSION -------------------

poly = PolynomialFeatures(degree=2)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_poly_train, y_train)
poly_pred = poly_model.predict(X_poly_test)

print("\n----- Polynomial Regression (Degree = 2) -----")
print("Predicted:", poly_pred)
print("MSE:", mean_squared_error(y_test, poly_pred))
print("R2 Score:", r2_score(y_test, poly_pred))
