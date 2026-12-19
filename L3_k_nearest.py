import pandas as pd
from sklearn.model_selection import train_test_split

data: pd.DataFrame = pd.read_csv("./wine.csv")
data.columns = ["class", "Alcohol", "Malicacid", "Ash", "Alcalinity_of_ash", "Magnesium", "Total_phenols", "Flavanoids", "Nonflavanoid_phenols", "Proanthocyanins", "Color_intensity", "Hue", "0D280_0D315_of_diluted_wines", "Proline"]

x: pd.DataFrame = data.drop(columns=["class"])
y: pd.Series = data["class"]

x_train, x_test, y_train, y_test = train_test_split(x, y)

