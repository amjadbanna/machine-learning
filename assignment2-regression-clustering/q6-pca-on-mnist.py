from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
digits = load_digits()
X = digits.data
y = digits.target

# Show first 40 digit images in a 4x10 grid
fig, axes = plt.subplots(4, 10, figsize=(14, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap='gray')
    ax.set_title(str(digits.target[i]), fontsize=8)
    ax.axis('off')
plt.suptitle('First 40 MNIST Digit Images')
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# 1-NN on original data
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)
print(f"1-NN accuracy on test set (original data): {knn.score(X_test, y_test):.4f}")

# PCA to 2 components — scatter plot
pca2 = PCA(n_components=2)
X_test_pca2 = pca2.fit_transform(X_train)
X_test_pca2 = pca2.transform(X_test)

scatter = plt.scatter(X_test_pca2[:, 0], X_test_pca2[:, 1], c=y_test, cmap='tab10', alpha=0.7)
plt.colorbar(scatter, label='Digit Label')
plt.xlabel('First PCA Component')
plt.ylabel('Second PCA Component')
plt.title('PCA (2 components) - MNIST Digits')
plt.show()

# Scree plot — cumulative explained variance
pca_full = PCA().fit(X_train)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance)
plt.axhline(y=0.90, color='red', linestyle='--', label='90% variance')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Scree Plot - MNIST Digits')
plt.legend()
plt.show()

# Number of components for 90% variance
n_components_90 = np.argmax(cumulative_variance >= 0.90) + 1
print(f"Number of components needed for 90% variance: {n_components_90}")

# Apply PCA with that many components and reconstruct
pca_90 = PCA(n_components=n_components_90)
X_train_pca90 = pca_90.fit_transform(X_train)
X_test_pca90 = pca_90.transform(X_test)
X_test_reconstructed = pca_90.inverse_transform(X_test_pca90)

# Plot original vs reconstructed for the first test image
fig, axes = plt.subplots(1, 2, figsize=(6, 3))
axes[0].imshow(X_test[0].reshape(8, 8), cmap='gray')
axes[0].set_title(f'Original (label={y_test[0]})')
axes[0].axis('off')
axes[1].imshow(X_test_reconstructed[0].reshape(8, 8), cmap='gray')
axes[1].set_title(f'Reconstructed ({n_components_90} components)')
axes[1].axis('off')
plt.suptitle('PCA Reconstruction')
plt.show()