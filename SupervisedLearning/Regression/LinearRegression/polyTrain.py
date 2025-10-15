import numpy as np
from LinearRegression import LinearRegression

import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split

def polynomial_features(X, degree):
    X_poly = X.copy()
    for d in range(2, degree + 1):
        X_poly = np.hstack((X_poly, X ** d))
    return X_poly

X, y = datasets.make_regression(n_samples=100, n_features=1, noise=20, random_state=42)

X_poly = polynomial_features(X, 3)

X_train, X_test, y_train, y_test = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)

# fig = plt.figure(figsize=(8, 6))
# plt.scatter(X[:, 0], y, color="b", marker="o", s=30)
# plt.show()

reg = LinearRegression(lr=0.1)
reg.fit(X_train, y_train)
predictions = reg.predict(X_test)


def mse(y_test, predictions):
    return np.mean((y_test - predictions) ** 2)


error_func = mse(y_test, predictions)
print(error_func)


y_predict_line = reg.predict(X_poly)

# cmap = plt.get_cmap("viridis")
# fig = plt.figure(figsize=(8, 6))
# m1 = plt.scatter(X_train, y_train, color="b", s=20)
# m1 = plt.scatter(X_test, y_test, color="yellow", s=20)
# plt.plot(X, y_predict_line, color="black", linewidth=2, label="prediction line")
# plt.show()
