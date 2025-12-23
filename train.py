# train.py
import numpy as np
from tensorflow.keras.datasets import mnist
from model_cnn import mnist_cnn


def train_model(save_path="mnist_model.keras"):
    print("[INFO] Loading MNIST...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # Tambah channel
    X_train = X_train.reshape(-1, 28, 28, 1) / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1) / 255.0

    print("Train shape:", X_train.shape)

    model = mnist_cnn(input_shape=(28, 28, 1))

    print("[INFO] Training model...")
    model.fit(
        X_train, y_train,
        epochs=5,
        validation_data=(X_test, y_test)
    )

    print("[INFO] Saving model:", save_path)
    model.save(save_path)
    return save_path
