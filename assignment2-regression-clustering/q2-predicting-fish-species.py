from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('q2-fish.csv')

X = df.drop(columns=['Species']).values
y = df['Species'].values
feature_names = df.drop(columns=['Species']).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

print(f"Accuracy of DT on training set: {dt.score(X_train, y_train):.4f}")
print(f"Accuracy of DT on test set: {dt.score(X_test, y_test):.4f}")
print(f"The DT depth: {dt.get_depth()}")
print(f"Most important feature: {feature_names[np.argmax(dt.feature_importances_)]}")

export_graphviz(dt, out_file='q2-dt-out.dot', feature_names=feature_names,
                class_names=dt.classes_, filled=True, rounded=True)

plt.barh(feature_names, dt.feature_importances_)
plt.xlabel('Feature Importance')
plt.title('DT Feature Importances - Fish Dataset')
plt.show()

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
print(f"Accuracy of RandomForest on training set: {rf.score(X_train, y_train):.4f}")
print(f"Accuracy of RandomForest on test set: {rf.score(X_test, y_test):.4f}")

gbdt = GradientBoostingClassifier(random_state=42)
gbdt.fit(X_train, y_train)
print(f"Accuracy of GradientBoosting on training set: {gbdt.score(X_train, y_train):.4f}")
print(f"Accuracy of GradientBoosting on test set: {gbdt.score(X_test, y_test):.4f}")