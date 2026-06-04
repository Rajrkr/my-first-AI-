import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("salary.csv")

X = df[["Experience"]]
y = df["Salary"]

model = LinearRegression()

model.fit(X, y)

# model.fit(X_train, y_train)


exp = int(input("Enter Experience: "))

new_data = pd.DataFrame({"Experience": [exp]})

result = model.predict(new_data)

print(f"Predicted Salary: ₹{result[0]:,.0f}")

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)