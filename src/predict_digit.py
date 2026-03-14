import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Load dataset
mnist = fetch_openml('mnist_784', version=1)

X = mnist.data
y = mnist.target

# Normalize
X = X / 255.0

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
mlp = MLPClassifier(hidden_layer_sizes=(128,64), max_iter=20, random_state=42)
mlp.fit(X_train, y_train)

# Pick a test digit
digit = X_test.iloc[0]

prediction = mlp.predict([digit])

# Convert to image
image = digit.values.reshape(28,28)

# Show image
plt.imshow(image, cmap='gray')
plt.title(f"Predicted Digit: {prediction[0]}")
plt.axis('off')
plt.show()