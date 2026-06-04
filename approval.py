import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("loan.csv")

X = df[["Age", "Income" ,"Credit Score"]]

y = df["Approved/Not Approved"]

model = LogisticRegression()

model.fit(X, y)

print("Model trained successfully!")

