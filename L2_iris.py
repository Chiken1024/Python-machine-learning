import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

data: pd.DataFrame = pd.read_csv("./iris.csv")

x: pd.DataFrame = data.drop(columns=["petal_width", "species"])
""" ENCODE SPECIES! """
y: pd.Series = data["petal_width"]

lr = LinearRegression()
pf = PolynomialFeatures(2)

x = pf.fit_transform(x)

lr.fit(x, y)

print(mean_absolute_error(y, lr.predict(x)), mean_squared_error(y, lr.predict(x)))