from sklearn.datasets import fetch_openml

print("Downloading MNIST dataset...")

mnist = fetch_openml('mnist_784', version=1)

X = mnist.data
y = mnist.target

print("Dataset loaded successfully!")

print("Feature shape:", X.shape)
print("Label shape:", y.shape)