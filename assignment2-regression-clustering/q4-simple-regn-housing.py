from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('q4-housing-data.csv')

X = df[['sqft_living']].values
y = df['price'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# Fit Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

print(f"R^2 score on training data: {lr.score(X_train, y_train):.4f}")
print(f"R^2 score on test data: {lr.score(X_test, y_test):.4f}")

sklearn_m = lr.coef_[0]
sklearn_b = lr.intercept_

xi = X_train.flatten()
yi = y_train
n = len(xi)

calc_m = (n * np.sum(xi * yi) - np.sum(xi) * np.sum(yi)) / \
           (n * np.sum(xi ** 2) - np.sum(xi) ** 2)
calc_b = (np.sum(yi) - calc_m * np.sum(xi)) / n

print(f"Slopes matched: {'Yes' if np.isclose(sklearn_m, calc_m) else 'No'}")
print(f"Intercepts matched: {'Yes' if np.isclose(sklearn_b, calc_b) else 'No'}")

x_line = np.linspace(X_train.min(), X_train.max(), 200)
plt.scatter(X_train, y_train, alpha=0.4, label='Training Points')
plt.plot(x_line, sklearn_m * x_line + sklearn_b, color='red', label='Best Fit Line')
plt.xlabel('sqft_living')
plt.ylabel('price')
plt.title('Housing Price vs Living Area')
plt.legend()
plt.show()