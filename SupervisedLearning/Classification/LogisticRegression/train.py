import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
import matplotlib.pyplot as plt
from LogisticRegression import LogisticRegression

bc = datasets.load_breast_cancer()
X, y = bc.data, bc.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

clf = LogisticRegression(lr=0.01)
clf.fit(X_train,y_train)
y_pred = clf.predict(X_test)

def accuracy(y_pred, y_test):
    return np.sum(y_pred==y_test)/len(y_test)

acc = accuracy(y_pred, y_test)
print(acc)

# Plotting results
plt.figure(figsize=(10, 4))
plt.plot(y_test[:50], 'bo', label='Actual')
plt.plot(y_pred[:50], 'r+', label='Predicted')
plt.title('Actual vs Predicted Labels (First 50 Test Samples)')
plt.xlabel('Sample Index')
plt.ylabel('Label')
plt.legend()
plt.show()