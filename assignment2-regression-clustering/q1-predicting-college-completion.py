from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
college_completion_df  = pd.read_csv('q1-college-completion.csv')

print(f'college_completion_df:\n{college_completion_df.head()}')

X = college_completion_df.drop(columns=['Completion']).values
y = college_completion_df['Completion'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# Plot training set
plt.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], color='red', label='Did Not Complete')
plt.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], color='blue', label='Completed')
plt.xlabel('GPA')
plt.ylabel('In_State')
plt.title('College Completion Training Data')
plt.legend()
plt.show()

# LinearSVC
lsvc = LinearSVC(max_iter=10000)
lsvc.fit(X_train, y_train)
print(f"Accuracy of LinearSVC on training set: {lsvc.score(X_train, y_train):.4f}")
print(f"Accuracy of LinearSVC on test set: {lsvc.score(X_test, y_test):.4f}")

# 3-NN
knn3 = KNeighborsClassifier(n_neighbors=3)
knn3.fit(X_train, y_train)
print(f"Accuracy of 3-NN on training set: {knn3.score(X_train, y_train):.4f}")
print(f"Accuracy of 3-NN on test set: {knn3.score(X_test, y_test):.4f}")

# 5-NN
knn5 = KNeighborsClassifier(n_neighbors=5)
knn5.fit(X_train, y_train)
print(f"Accuracy of 5-NN on training set: {knn5.score(X_train, y_train):.4f}")
print(f"Accuracy of 5-NN on test set: {knn5.score(X_test, y_test):.4f}")

# Decision Tree
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)
print(f"Accuracy of DT on training set: {dt.score(X_train, y_train):.4f}")
print(f"Accuracy of DT on test set: {dt.score(X_test, y_test):.4f}")

# Random Forest
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
print(f"Accuracy of RandomForest on training set: {rf.score(X_train, y_train):.4f}")
print(f"Accuracy of RandomForest on test set: {rf.score(X_test, y_test):.4f}")

# Gradient Boosting DT
gbdt = GradientBoostingClassifier(random_state=42)
gbdt.fit(X_train, y_train)
print(f"Accuracy of GradientBoostingDT on training set: {gbdt.score(X_train, y_train):.4f}")
print(f"Accuracy of GradientBoostingDT on test set: {gbdt.score(X_test, y_test):.4f}")

# Kernelized SVM
ksvc = SVC(C=10)
ksvc.fit(X_train, y_train)
print(f"Accuracy of kSVC on training set: {ksvc.score(X_train, y_train):.4f}")
print(f"Accuracy of kSVC on test set: {ksvc.score(X_test, y_test):.4f}")