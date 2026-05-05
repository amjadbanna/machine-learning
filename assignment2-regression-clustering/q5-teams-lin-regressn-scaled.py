from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('q5-teams-data.csv')

X = df.drop(columns=['Runs', 'Year', 'Team'])
y = df['Runs']
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# Manual standardization 
train_mean = X_train.mean()
train_std = X_train.std()
X_train_scaled = (X_train - train_mean) / train_std
X_test_scaled = (X_test - train_mean) / train_std

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
print(f"R^2 score on training data (linear): {lr.score(X_train_scaled, y_train):.4f}")
print(f"R^2 score on test data (linear): {lr.score(X_test_scaled, y_test):.4f}")

# Ridge Regression
for alpha in [1.0, 10.0, 0.1]:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_scaled, y_train)
    print(f"R^2 on training set (Ridge alpha={alpha}): {ridge.score(X_train_scaled, y_train):.4f}")
    print(f"R^2 on test set (Ridge alpha={alpha}): {ridge.score(X_test_scaled, y_test):.4f}")

# Lasso Regression
for alpha in [1.0, 0.1, 10.0]:
    lasso = Lasso(alpha=alpha, max_iter=10000)
    lasso.fit(X_train_scaled, y_train)
    print(f"R^2 on training set (Lasso alpha={alpha}): {lasso.score(X_train_scaled, y_train):.4f}")
    print(f"R^2 on test set (Lasso alpha={alpha}): {lasso.score(X_test_scaled, y_test):.4f}")

# Plot Ridge vs Lasso coefficients
ridge_best = Ridge(alpha=1.0).fit(X_train_scaled, y_train)
lasso_best = Lasso(alpha=0.1, max_iter=10000).fit(X_train_scaled, y_train)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].barh(feature_names, ridge_best.coef_)
axes[0].set_title('Ridge (alpha=1.0) Coefficients')
axes[1].barh(feature_names, lasso_best.coef_)
axes[1].set_title('Lasso (alpha=0.1) Coefficients')
plt.tight_layout()
plt.show()

# Features zeroed out by Lasso
zero_features = [feature_names[i] for i, c in enumerate(lasso_best.coef_) if c == 0.0]
print(f"Features with zero coefficients: {zero_features}")