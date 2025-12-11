import csv
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Read dataset from CSV
X = []   # Features: Height, Weight
y = []   # Labels: Fit / Unfit

with open("Exp5data.csv") as file:
    reader = csv.reader(file)
    next(reader)  # Skip header
    for row in reader:
        X.append([int(row[0]), int(row[1])])  # Height, Weight
        y.append(row[2])                      # Class

# Step 2: Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

# Step 3: Create K-NN model (K = 3)
model = KNeighborsClassifier(n_neighbors=3)

# Step 4: Train the model
model.fit(X_train, y_train)

# Step 5: Predict test data
y_pred = model.predict(X_test)

# Step 6: Display accuracy
print("Actual   :", y_test)
print("Predicted:", list(y_pred))
print("Accuracy :", accuracy_score(y_test, y_pred))

# Step 7: Predict a new sample
new_sample = [[172, 68]]   # Height=172, Weight=68
result = model.predict(new_sample)

print("\nNew Sample:", new_sample[0])
print("Predicted Class:", result[0])
