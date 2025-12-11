import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("Exp1.csv")

print("First Five Rows:\n", df.head())

print("\nStatistical Description:\n", df.describe())

print("\nColumns & Data Types:\n", df.dtypes)

print("\nNull Values:\n", df.isnull().sum())

df.fillna(df.mode().iloc[0], inplace=True)

X = df[['Area', 'Bedrooms']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

model = LinearRegression()
model.fit(X_train, y_train)


new_house = pd.DataFrame([[1600, 3]],
                         columns=['Area', 'Bedrooms'])

predicted_price = model.predict(new_house)

print("\nPredicted House Price:", int(predicted_price[0]))
