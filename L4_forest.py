import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn
import matplotlib.pyplot as plt

data: pd.DataFrame = pd.read_csv("./student-mat.csv")

""""""
#data = data.drop(columns=["G1", "G2"])
""""""

encoder: LabelEncoder = LabelEncoder()

for column in data.select_dtypes("str"):
  data[column] = encoder.fit_transform(data[column])

x: pd.DataFrame = data.drop(columns=["G3"])
y: pd.Series = data["G3"]

x_train, x_test, y_train, y_test = train_test_split(x, y)
smote: SMOTE = SMOTE(sampling_strategy={x: 56 for x in y.value_counts().index})
x_train, y_train = smote.fit_resample(x_train, y_train)

forest: RandomForestClassifier = RandomForestClassifier(100)
forest.fit(x_train, y_train)

y_pred = forest.predict(x_test)

print(accuracy_score(y_test, y_pred))

seaborn.heatmap(confusion_matrix(y_test, y_pred), annot=True)
plt.show()