import numpy as np
import torch

from models.deep_learning.pytorch_models import HRVTransformerForecaster, SleepStageBiLSTM, train_classification_model, train_regression_model
from models.deep_learning.tensorflow_models import VitalsAnomalyAutoencoder, build_ecg_waveform_cnn, synthesize_ecg_waveforms


def test_sleep_stage_bilstm_forward_shape():
    model = SleepStageBiLSTM(input_dim=4, n_classes=4)
    x = torch.randn(8, 10, 4)
    out = model(x)
    assert out.shape == (8, 4)


def test_sleep_stage_bilstm_trains():
    model = SleepStageBiLSTM(input_dim=4, n_classes=4)
    X = np.random.randn(40, 10, 4)
    y = np.random.randint(0, 4, size=40)
    result = train_classification_model(model, X, y, epochs=2)
    assert "acc" in result["final"]


def test_hrv_transformer_forecaster_forward_shape():
    model = HRVTransformerForecaster(input_dim=4, horizon=3)
    x = torch.randn(5, 14, 4)
    out = model(x)
    assert out.shape == (5, 3)


def test_vitals_autoencoder_flags_anomaly():
    X = np.random.normal(0, 1, size=(100, 3))
    ae = VitalsAnomalyAutoencoder(input_dim=3)
    ae.fit(X, epochs=5)
    anomalous = np.array([[50, -50, 100]])
    assert ae.is_anomaly(anomalous)[0]


def test_ecg_cnn_trains_on_synthetic_waveforms():
    X, y = synthesize_ecg_waveforms(n_samples=60, sequence_length=50)
    model = build_ecg_waveform_cnn(sequence_length=50, n_classes=3)
    history = model.fit(X, y, epochs=1, batch_size=16, verbose=0)
    assert "loss" in history.history
