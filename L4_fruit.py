import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

x_train = [
  [1, 2],
  [5, 4],
  [2, 1],
  [6, 5],
  [1, 3]
]
y_train = [
  "Apple",
  "Orange",
  "Apple",
  "Orange",
  "Apple"
]

x_test = [[2, 3]]

kn: KNeighborsClassifier = KNeighborsClassifier(3)
kn.fit(x_train, y_train)

print(kn.predict(x_test))

# plt.scatter([1, 2, 1], [2, 1, 3], c="red")
# plt.scatter([5, 6], [4, 5], c="orange")
# plt.scatter([2], [3], c="black")
# plt.show()