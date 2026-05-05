import sys
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from PIL import Image

# Load and train on MNIST digits
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, random_state=0)

mlp = MLPClassifier(max_iter=1000, random_state=42)
mlp.fit(X_train, y_train)

# Accept image path from command line
if len(sys.argv) < 2:
    print("Usage: python3 q3-mnist-classn.py <path-to-image>")
    sys.exit(1)

# Load, resize, and preprocess the image
img = Image.open(sys.argv[1]).convert('L')
img = img.resize((8, 8))
img_array = np.array(img, dtype=np.float64)

# Invert if white background (digits dataset uses dark background)
if img_array.mean() > 127:
    img_array = 255 - img_array

# Scale to 0-16 range to match sklearn digits dataset
img_array = img_array / 255.0 * 16.0

prediction = mlp.predict(img_array.flatten().reshape(1, -1))
print(f"Hmmm, it looks to me like that was a {prediction[0]}")