import pandas as pd
from sklearn.mixture import GaussianMixture
import numpy as np

# Step 1: Load dataset
data = pd.read_csv("Exp10data.csv")
print("Dataset:\n", data, "\n")

X = data[['X', 'Y']]

# Step 2: Create EM Model (Gaussian Mixture)
model = GaussianMixture(n_components=2, random_state=1)

# Step 3: Train the model using EM Algorithm
model.fit(X)

# Step 4: Predict the clusters
labels = model.predict(X)

# Step 5: Display results
print("Cluster Labels:")
print(labels)

# Step 6: Display cluster means
print("\nCluster Means:")
print(model.means_)
