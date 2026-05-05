from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)

knn1 = KNeighborsClassifier(n_neighbors=1)
knn1.fit(X_train, y_train)
score1 = knn1.score(X_test, y_test)
print(f"k=1, accuracy={score1:.4f}")

knn5 = KNeighborsClassifier(n_neighbors=5)
knn5.fit(X_train, y_train)
score5 = knn5.score(X_test, y_test)
print(f"k=5, accuracy={score5:.4f}")

knn15 = KNeighborsClassifier(n_neighbors=15)
knn15.fit(X_train, y_train)
score15 = knn15.score(X_test, y_test)
print(f"k=15, accuracy={score15:.4f}")

scores = [(1, score1), (5, score5), (15, score15)]
best_k, best_accuracy = max(scores, key=lambda x: x[1])

print(f"Best k: {best_k} with accuracy: {best_accuracy:.4f}")