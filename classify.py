
import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("result.csv")

X = df[["Hours"]]
y = df["Result"]

model = LogisticRegression()

model.fit(X, y)

hours = int(input("Enter Hours Studied: "))

new_data = pd.DataFrame({"Hours": [hours]})

result = model.predict(new_data)

if result[0] == 1:
    print("Pass")
else:
    print("Fail")