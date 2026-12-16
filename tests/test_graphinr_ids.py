import numpy as np
import pandas as pd

from src.graphinr_ids import GraphINRConfig, GraphINRIDS, SpectralGraphEncoder


def _flows(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.normal(0.25, 0.05, size=(rows, 8)),
        columns=[f"feature_{index}" for index in range(8)],
    )
    frame.insert(0, "timestamp", np.arange(rows, dtype=float))
    frame.insert(0, "dst_ip", [f"10.0.0.{index % 4}" for index in range(rows)])
    frame.insert(0, "src_ip", [f"10.0.0.{index % 3}" for index in range(rows)])
    frame["label"] = 0
    return frame


def test_spectral_encoding_is_deterministic_and_handles_unknown_endpoints():
    frame = _flows(20, 1)
    encoder = SpectralGraphEncoder(spectral_dim=4).fit(
        frame["src_ip"].to_numpy(), frame["dst_ip"].to_numpy()
    )
    first = encoder.transform(frame["src_ip"].to_numpy(), frame["dst_ip"].to_numpy())
    second = encoder.transform(frame["src_ip"].to_numpy(), frame["dst_ip"].to_numpy())
    unknown = encoder.transform(np.array(["unknown"]), np.array(["unknown"]))

    assert np.array_equal(first, second)
    assert first.shape == (20, 12)
    assert np.array_equal(unknown, np.zeros((1, 12), dtype=np.float32))


def test_fit_score_predict_and_save_load(tmp_path):
    frame = _flows(80, 2)
    train, validation, calibration = frame.iloc[:48], frame.iloc[48:64], frame.iloc[64:]
    detector = GraphINRIDS(
        config=GraphINRConfig(
            spectral_dim=4,
            temporal_frequencies=4,
            hidden_width=16,
            hidden_layers=2,
            epochs=2,
            batch_size=16,
            use_hfd=True,
            use_gcm=True,
        )
    )
    detector.fit(train, validation, calibration)
    scores = detector.score(frame)
    predictions = detector.predict(frame)

    assert scores.shape == (80,)
    assert predictions.shape == (80,)
    assert np.isfinite(scores).all()
    assert detector.threshold is not None

    path = tmp_path / "detector.pt"
    detector.save(path)
    restored = GraphINRIDS.load(path)
    assert np.allclose(restored.score(frame), scores)
    assert np.array_equal(restored.predict(frame), predictions)
