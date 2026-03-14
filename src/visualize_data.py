import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

# Load dataset
mnist = fetch_openml('mnist_784', version=1)

X = mnist.data
y = mnist.target

# Select first image
image = X.iloc[0]

# Convert 784 → 28x28
image = image.values.reshape(28,28)

# Show image
plt.imshow(image, cmap='gray')
plt.title(f"Label: {y[0]}")
plt.axis('off')
plt.show()