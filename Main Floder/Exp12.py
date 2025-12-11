import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load dataset
df = pd.read_csv("Exp12data.csv")
print("Dataset:\n", df, "\n")

# Step 2: Split features and target
X = df[['SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth']]
y = df['Species']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Step 4: Create K-NN model (k = 3)
model = KNeighborsClassifier(n_neighbors=3)

# Step 5: Train the model
model.fit(X_train, y_train)

# Step 6: Predict on test data
y_pred = model.predict(X_test)

# Step 7: Display results
print("Actual   :", list(y_test))
print("Predicted:", list(y_pred))
print("\nAccuracy :", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 8: Classify a new iris flower
new_sample = [[5.9, 3.0, 5.1, 1.8]]  # example: sepal & petal measurements
new_pred = model.predict(new_sample)

print("\nNew Sample (SL, SW, PL, PW):", new_sample[0])
print("Predicted Species:", new_pred[0])
