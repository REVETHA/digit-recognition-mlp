# Handwritten Digit Recognition using Multilayer Perceptron (MLP)

## Project Overview

This project implements a **Handwritten Digit Recognition System** using a **Multilayer Perceptron (MLP)** neural network.
The model is trained on the **MNIST dataset**, which contains thousands of handwritten digit images (0–9).

The system learns patterns from the dataset and predicts the digit represented in an image.

---

## Dataset

This project uses the **MNIST Handwritten Digit Dataset**, which contains:

* **70,000 images** of handwritten digits
* **60,000 training samples**
* **10,000 testing samples**
* Each image size: **28 × 28 pixels**

Pixel values range from **0–255** representing grayscale intensity.

---

## Technologies Used

* Python
* Scikit-learn
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Streamlit
* OpenCV
* Joblib

---

## Machine Learning Model

The classifier used is a **Multilayer Perceptron (MLP)** with:

* Input Layer: **784 neurons (28×28 pixels)**
* Hidden Layer 1: **256 neurons**
* Hidden Layer 2: **128 neurons**
* Output Layer: **10 neurons (digits 0–9)**

Activation Function: **ReLU**

Optimizer: **Adam**

---

## Model Training

The dataset is normalized and split into training and testing sets.

```
Training Data: 80%
Testing Data: 20%
```

The trained model achieves approximately:

**Accuracy ≈ 97%**

---

## Evaluation

Model performance is evaluated using:

* Accuracy Score
* Confusion Matrix

These metrics help understand the prediction performance across all digit classes.

---

## Author

**Revetha K**
