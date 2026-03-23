import json
import os
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

SEED = 42
ZIP_PATH = "Data Set For Task-20260306T061053Z-3-001.zip"
ZIP_ENTRY = "Data Set For Task/1) iris.csv"
OUTPUT_DIR = "task3_outputs"


def load_iris_from_zip(zip_path: str, zip_entry: str):
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(zip_entry) as csv_file:
            raw = np.genfromtxt(csv_file, delimiter=",", dtype=str, skip_header=1)

    x = raw[:, :-1].astype(np.float32)
    y_raw = raw[:, -1]

    class_names = sorted(np.unique(y_raw).tolist())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    y = np.array([class_to_idx[label] for label in y_raw], dtype=np.int32)

    return x, y, class_names


def split_dataset(x, y, train_ratio=0.7, val_ratio=0.15, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(x.shape[0])
    rng.shuffle(idx)

    x = x[idx]
    y = y[idx]

    n = x.shape[0]
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    x_train, y_train = x[:train_end], y[:train_end]
    x_val, y_val = x[train_end:val_end], y[train_end:val_end]
    x_test, y_test = x[val_end:], y[val_end:]

    return x_train, y_train, x_val, y_val, x_test, y_test


def normalize_with_train_stats(x_train, x_val, x_test):
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std == 0] = 1.0

    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std
    return x_train, x_val, x_test, mean, std


def build_model(input_dim: int, num_classes: int):
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="input_layer"),
            layers.Dense(32, activation="relu", name="hidden_layer_1"),
            layers.Dense(16, activation="relu", name="hidden_layer_2"),
            layers.Dense(num_classes, activation="softmax", name="output_layer"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history, out_dir):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.history["accuracy"], label="Training Accuracy", marker="o")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation Accuracy", marker="o")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.history["loss"], label="Training Loss", marker="o")
    plt.plot(epochs, history.history["val_loss"], label="Validation Loss", marker="o")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    curve_path = os.path.join(out_dir, "training_curves.png")
    plt.savefig(curve_path, dpi=150)
    plt.close()


def main():
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(ZIP_PATH):
        raise FileNotFoundError(
            f"Could not find '{ZIP_PATH}' in the workspace. Place the uploaded zip next to this script."
        )

    print("Loading uploaded dataset from zip...")
    x, y, class_names = load_iris_from_zip(ZIP_PATH, ZIP_ENTRY)
    num_classes = len(class_names)
    print(f"Dataset loaded: {x.shape[0]} samples, {x.shape[1]} features, {num_classes} classes")

    print("Splitting into train/validation/test...")
    x_train, y_train, x_val, y_val, x_test, y_test = split_dataset(x, y)

    print("Normalizing features using training-set statistics...")
    x_train, x_val, x_test, mean, std = normalize_with_train_stats(x_train, x_val, x_test)

    print("One-hot encoding labels...")
    y_train_oh = keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=num_classes)
    y_test_oh = keras.utils.to_categorical(y_test, num_classes=num_classes)

    print("Building feed-forward neural network...")
    model = build_model(input_dim=x_train.shape[1], num_classes=num_classes)

    print("Training model with backpropagation...")
    history = model.fit(
        x_train,
        y_train_oh,
        epochs=80,
        batch_size=16,
        validation_data=(x_val, y_val_oh),
        verbose=1,
    )

    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test_oh, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    print("Saving model architecture and weights...")
    with open(os.path.join(OUTPUT_DIR, "model_architecture.txt"), "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))
    with open(os.path.join(OUTPUT_DIR, "model_architecture.json"), "w", encoding="utf-8") as f:
        f.write(model.to_json())
    model.save(os.path.join(OUTPUT_DIR, "iris_classifier.keras"))

    print("Saving training curves...")
    save_training_curves(history, OUTPUT_DIR)

    metrics = {
        "dataset": "Iris (from uploaded zip)",
        "samples_total": int(x.shape[0]),
        "features": int(x.shape[1]),
        "classes": class_names,
        "train_samples": int(x_train.shape[0]),
        "validation_samples": int(x_val.shape[0]),
        "test_samples": int(x_test.shape[0]),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_validation_loss": float(history.history["val_loss"][-1]),
        "final_validation_accuracy": float(history.history["val_accuracy"][-1]),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "normalization_mean": mean.flatten().tolist(),
        "normalization_std": std.flatten().tolist(),
    }

    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, "final_metrics.txt"), "w", encoding="utf-8") as f:
        f.write("Final Metrics\n")
        f.write("=" * 40 + "\n")
        f.write(f"Final Training Loss: {metrics['final_train_loss']:.4f}\n")
        f.write(f"Final Training Accuracy: {metrics['final_train_accuracy']:.4f}\n")
        f.write(f"Final Validation Loss: {metrics['final_validation_loss']:.4f}\n")
        f.write(f"Final Validation Accuracy: {metrics['final_validation_accuracy']:.4f}\n")
        f.write(f"Test Loss: {metrics['test_loss']:.4f}\n")
        f.write(f"Test Accuracy: {metrics['test_accuracy']:.4f}\n")

    print(f"Artifacts saved in: {OUTPUT_DIR}")
    print("Task 3 completed successfully.")


if __name__ == "__main__":
    main()
