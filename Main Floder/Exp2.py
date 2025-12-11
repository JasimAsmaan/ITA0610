# Candidate-Elimination (simple CSV version)
# Save this as exp2_candidate_elim.py and keep exp2.csv in the same folder.

import csv

# Read CSV file (exp2.csv)
with open('Exp2_data.csv', newline='') as f:
    reader = csv.reader(f)
    data = list(reader)

# Number of attributes (last column is label)
num_attr = len(data[0]) - 1

# Initialize S (most specific) and G (most general)
S = ['Ø'] * num_attr
G = ['?'] * num_attr   # simple single general hypothesis for classroom demo

print("Initial S:", S)
print("Initial G:", G)

# Process each training example
for row in data:
    attributes = row[:-1]
    label = row[-1].strip()    # 'Yes' or 'No'

    if label == "Yes":
        # Positive example:
        # 1) Remove any G that is inconsistent (we keep simple single G here)
        # 2) Generalize S minimally to include this example
        for i in range(num_attr):
            if S[i] == 'Ø':
                S[i] = attributes[i]
            elif S[i] != attributes[i]:
                S[i] = '?'
    else:
        # Negative example:
        # Specialize G minimally to exclude this negative example.
        # In this simple version we check each attribute and if G has '?'
        # and the negative example's value differs from S, set G[i] to that value.
        for i in range(num_attr):
            if G[i] == '?' and attributes[i] != S[i]:
                G[i] = attributes[i]

    print("\nAfter example:", row)
    print("S:", S)
    print("G:", G)

print("\nFinal Version Space (simple boundaries):")
print("S (most specific):", S)
print("G (most general) : ", G)
