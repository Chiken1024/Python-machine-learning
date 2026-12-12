import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

data: pd.DataFrame = pd.read_csv("./advertising.csv")

x_tv: np.ndarray = np.array(data["TV"]).reshape(-1, 1)
x_all: np.ndarray = data.drop(columns=["Sales"])
y: np.ndarray = np.array(data["Sales"])

lr_tv = LinearRegression()
lr_all = LinearRegression()

lr_tv.fit(x_tv, y)
lr_all.fit(x_all, y)

y_pred_tv = lr_tv.predict(x_tv)
y_pred_all = lr_all.predict(x_all)

print(mean_absolute_error(y, lr_tv.predict(x_tv)), mean_squared_error(y, lr_tv.predict(x_tv)))
print(mean_absolute_error(y, lr_all.predict(x_all)), mean_squared_error(y, lr_all.predict(x_all)))