"""TensorFlow/Keras deep learning: a dense autoencoder for unsupervised
cardiac-signal anomaly detection (reconstruction error as anomaly score),
and a 1D-CNN waveform classifier for ECG-like single-lead traces.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_vitals_autoencoder(input_dim: int, latent_dim: int = 4) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(16, activation="relu")(inputs)
    x = layers.Dense(8, activation="relu")(x)
    latent = layers.Dense(latent_dim, activation="relu", name="latent")(x)
    x = layers.Dense(8, activation="relu")(latent)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(input_dim, activation="linear")(x)

    model = keras.Model(inputs, outputs, name="vitals_autoencoder")
    model.compile(optimizer="adam", loss="mse")
    return model


class VitalsAnomalyAutoencoder:
    """Trains only on "normal" days; a large reconstruction error on a
    held-out day flags it as physiologically anomalous (complements the
    IsolationForest baseline in `models/ml/health_models.py`).
    """

    def __init__(self, input_dim: int, latent_dim: int = 4, threshold_percentile: float = 95.0):
        self.model = build_vitals_autoencoder(input_dim, latent_dim)
        self.threshold_percentile = threshold_percentile
        self.threshold_: float | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray, epochs: int = 50, batch_size: int = 16, validation_split: float = 0.1) -> dict:
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0) + 1e-6
        X_norm = (X - self.mean_) / self.std_
        history = self.model.fit(X_norm, X_norm, epochs=epochs, batch_size=batch_size, validation_split=validation_split, verbose=0)
        recon = self.model.predict(X_norm, verbose=0)
        errors = np.mean((X_norm - recon) ** 2, axis=1)
        self.threshold_ = float(np.percentile(errors, self.threshold_percentile))
        return {"final_loss": float(history.history["loss"][-1]), "threshold": self.threshold_}

    def score(self, X: np.ndarray) -> np.ndarray:
        X_norm = (X - self.mean_) / self.std_
        recon = self.model.predict(X_norm, verbose=0)
        return np.mean((X_norm - recon) ** 2, axis=1)

    def is_anomaly(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold_


def build_ecg_waveform_cnn(sequence_length: int = 200, n_classes: int = 3) -> keras.Model:
    """1D-CNN over a single-lead ECG-like waveform -> {Sinus Rhythm,
    Atrial Fibrillation, Inconclusive}, mirroring the on-device ECG app's
    classifier (simplified for a synthetic-data demo).
    """
    inputs = keras.Input(shape=(sequence_length, 1))
    x = layers.Conv1D(16, 7, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(32, 5, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 3, activation="relu", padding="same")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="ecg_waveform_cnn")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def synthesize_ecg_waveforms(n_samples: int = 300, sequence_length: int = 200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight synthetic single-lead traces: sinus rhythm = regular
    sinusoidal peaks; AFib = irregular peak spacing; inconclusive = noisy
    flat signal. Not physiologically exact — purely so the CNN above has
    something non-trivial to train on in this reference repo.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, sequence_length)
    X, y = [], []
    for i in range(n_samples):
        label = i % 3
        if label == 0:
            wave = np.sin(t * 2) + 0.05 * rng.standard_normal(sequence_length)
        elif label == 1:
            jitter = rng.uniform(0.5, 2.0, size=sequence_length)
            wave = np.sin(t * jitter) + 0.1 * rng.standard_normal(sequence_length)
        else:
            wave = 0.3 * rng.standard_normal(sequence_length)
        X.append(wave)
        y.append(label)
    X = np.array(X)[..., np.newaxis]
    return X, np.array(y)
