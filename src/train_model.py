from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import joblib

print("Loading MNIST dataset...")

# Load MNIST dataset
mnist = fetch_openml('mnist_784', version=1)

X = mnist.data
y = mnist.target

print("Dataset loaded")
print("Dataset shape:", X.shape)

# Normalize pixel values
X = X / 255.0

print("Data normalized")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

print("Training the MLP model...")

# Improved MLP model
mlp = MLPClassifier(
    hidden_layer_sizes=(256,128),
    activation='relu',
    solver='adam',
    max_iter=80,
    random_state=42
)

# Train model
mlp.fit(X_train, y_train)

print("Training complete!")

# Predictions
y_pred = mlp.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Save trained model
joblib.dump(mlp, "models/mlp_model.pkl")

print("Model saved to models/mlp_model.pkl")