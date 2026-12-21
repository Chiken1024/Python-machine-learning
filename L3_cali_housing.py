from sklearn.datasets import fetch_california_housing
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


data: tuple = fetch_california_housing()

x = pd.DataFrame(data["data"])
y = pd.Series(data["target"])


x_train, x_test, y_train, y_test = train_test_split(x, y)


lr: LinearRegression = LinearRegression()
lr.fit(x_train, y_train)


y_pred = lr.predict(x_test)

print(mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred))