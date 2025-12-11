import csv

# Read CSV file
with open("exp1.csv", newline='') as f:
    reader = csv.reader(f)
    data = list(reader)

# Number of attributes (last column is OUTPUT)
num_attr = len(data[0]) - 1

# Initialize the most specific hypothesis
S = ['Ø'] * num_attr

print("Initial Hypothesis S:", S)

# Process each training example
for row in data:
    attributes = row[:-1]
    label = row[-1]

    if label == "Yes":     # Only positive examples update S
        for i in range(num_attr):
            if S[i] == 'Ø':
                S[i] = attributes[i]
            elif S[i] != attributes[i]:
                S[i] = '?'

    print("\nAfter example:", row)
    print("S:", S)

print("\nFinal Most Specific Hypothesis:")
print(S)
