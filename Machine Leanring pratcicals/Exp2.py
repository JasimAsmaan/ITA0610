import csv

with open("Exp2.csv") as f:
    data = list(csv.reader(f))[1:]   # skip header

hypothesis = ['0'] * (len(data[0]) - 1)

print("Initial Hypothesis:", hypothesis)

for row in data:
    X = row[:-1]
    y = row[-1]

    if y == "Yes":
        for i in range(len(hypothesis)):
            if hypothesis[i] == '0':
                hypothesis[i] = X[i]
            elif hypothesis[i] != X[i]:
                hypothesis[i] = '?'

    print("Hypothesis:", hypothesis)

print("\nFinal Hypothesis:", hypothesis)
