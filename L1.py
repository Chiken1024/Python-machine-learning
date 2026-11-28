import matplotlib.pyplot as plt
import seaborn
import numpy as np
from sklearn.linear_model import LinearRegression


x = np.array([20, 30, 40, 50])

y = np.array([30, 40, 50, 60])


nom = sum((x - x.mean()) * (y - y.mean()))

den = sum((x - x.mean()) ** 2)

slope = nom / den

# y.mean() = slope * x.mean() + c
# c = y.mean() - slope * x.mean()

c = y.mean() - slope * x.mean()


# print(slope * 100 + c)


lr = LinearRegression()
x = x.reshape(-1, 1)
print(x)
lr.fit(x, y)

print(lr.coef_, lr.intercept_)


seaborn.regplot(x=x, y=y)
plt.show()