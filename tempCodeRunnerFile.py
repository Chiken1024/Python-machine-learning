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