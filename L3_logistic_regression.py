import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import seaborn
import matplotlib.pyplot as plt

data: pd.DataFrame = pd.read_csv("./titanic.csv")
data["Age"] = data["Age"].fillna(data["Age"].median())
data = data.dropna()

encoder: LabelEncoder = LabelEncoder()

for column in data.select_dtypes("str"):
  data[column] = encoder.fit_transform(data[column])

x: pd.DataFrame = data.drop(columns=["Survived", "PassengerId", "Cabin", "Name", "Ticket"])
y: pd.Series = data["Survived"]

lr: LogisticRegression = LogisticRegression()

x_train, x_test, y_train, y_test = train_test_split(x, y)

lr.fit(x_train, y_train)

y_pred = lr.predict(x_test)

print(
  f"{accuracy_score(y_test, y_pred) * 100:.2f}%",
  classification_report(y_test, y_pred),
  confusion_matrix(y_test, y_pred)
)

seaborn.heatmap(confusion_matrix(y_test, y_pred), annot=True)
plt.show()