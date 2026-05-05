import sys
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris

sepal_length = float(sys.argv[1])
sepal_width = float(sys.argv[2])
petal_length = float(sys.argv[3])
petal_width = float(sys.argv[4])

iris_dataset = load_iris()


X_train, X_test, y_train, y_test = train_test_split(
    iris_dataset['data'], iris_dataset['target'], random_state=0)


knnClassifier = KNeighborsClassifier(n_neighbors=3)
knnModel = knnClassifier.fit(X_train, y_train)

X_new = [[sepal_length, sepal_width, petal_length, petal_width]]
prediction = knnModel.predict(X_new)

print(iris_dataset['target_names'][prediction][0])