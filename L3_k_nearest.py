import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn
import matplotlib.pyplot as plt

data: pd.DataFrame = pd.read_csv("./wine.csv")
data.columns = ["class", "Alcohol", "Malicacid", "Ash", "Alcalinity_of_ash", "Magnesium", "Total_phenols", "Flavanoids", "Nonflavanoid_phenols", "Proanthocyanins", "Color_intensity", "Hue", "0D280_0D315_of_diluted_wines", "Proline"]

scaler = StandardScaler()

x: pd.DataFrame = data.drop(columns=["class"])
y: pd.Series = data["class"]

x = scaler.fit_transform(x)

print(x)

x_train, x_test, y_train, y_test = train_test_split(x, y)

kn: KNeighborsClassifier = KNeighborsClassifier(5)
kn.fit(x_train, y_train)

y_pred = kn.predict(x_test)

print(accuracy_score(y_test, y_pred))

seaborn.heatmap(confusion_matrix(y_test, y_pred), annot=True)
plt.show()