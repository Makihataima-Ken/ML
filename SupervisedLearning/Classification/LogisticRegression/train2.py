import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
import matplotlib.pyplot as plt
from LogisticRegression import LogisticRegression

# Load dataset
bc = datasets.load_breast_cancer()
X, y = bc.data, bc.target

# For visualization, use only the first two features
X_vis = X[:, :2]

# Split for training and testing
X_train, X_test, y_train, y_test = train_test_split(X_vis, y, test_size=0.2, random_state=1234)

# Train model
clf = LogisticRegression(lr=0.01)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Accuracy function
def accuracy(y_pred, y_test):
    return np.sum(y_pred == y_test) / len(y_test)

acc = accuracy(y_pred, y_test)
print(f"Accuracy: {acc:.3f}")

# Plot decision boundary
plt.figure(figsize=(8, 6))

# Scatter plot of training data
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='bwr', alpha=0.7, edgecolor='k', label='Train')

# Create mesh grid for decision boundary
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
Z = clf.predict(grid)
Z = np.array(Z).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.2, cmap='bwr')

plt.xlabel(bc.feature_names[0])
plt.ylabel(bc.feature_names[1])
plt.title('Logistic Regression Decision Boundary')
plt.legend()
plt.show()