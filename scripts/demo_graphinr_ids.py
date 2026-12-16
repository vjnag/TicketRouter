"""Offline smoke demonstration for GraphINR-IDS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.graphinr_ids import GraphINRConfig, GraphINRIDS, evaluation_metrics


def make_synthetic_data(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    endpoints = [f"10.0.0.{index}" for index in range(1, 33)]
    sources = rng.choice(endpoints, size=rows)
    destinations = rng.choice(endpoints, size=rows)
    timestamps = np.cumsum(rng.gamma(shape=2.0, scale=0.25, size=rows))
    features = rng.normal(loc=0.35, scale=0.08, size=(rows, 36))
    features[:, :8] += np.sin(timestamps[:, None] / 20.0) * 0.03
    labels = np.zeros(rows, dtype=np.int64)

    attack_count = rows // 3
    attack_indices = rng.choice(rows, size=attack_count, replace=False)
    features[attack_indices, :12] += rng.normal(0.8, 0.18, size=(attack_count, 12))
    features[attack_indices, 12:24] *= rng.uniform(1.5, 2.5, size=(attack_count, 12))
    labels[attack_indices] = 1

    frame = pd.DataFrame(features, columns=[f"feature_{index}" for index in range(36)])
    frame.insert(0, "timestamp", timestamps)
    frame.insert(0, "dst_ip", destinations)
    frame.insert(0, "src_ip", sources)
    frame["label"] = labels
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/graphinr_ids_demo.pt"))
    args = parser.parse_args()

    data = make_synthetic_data(args.rows, args.seed)
    benign = data[data["label"] == 0]
    train = benign.iloc[: int(0.6 * len(benign))]
    validation = benign.iloc[int(0.6 * len(benign)) : int(0.8 * len(benign))]
    calibration = benign.iloc[int(0.8 * len(benign)) :]
    test = data.iloc[::2]

    config = GraphINRConfig(
        hidden_width=32,
        hidden_layers=2,
        epochs=8,
        batch_size=128,
        learning_rate=5e-4,
        use_hfd=False,
        use_gcm=False,
    )
    detector = GraphINRIDS(config=config)
    detector.fit(train, validation, calibration)
    scores = detector.score(test)
    predictions = scores > detector.threshold
    metrics = evaluation_metrics(test["label"].to_numpy(), predictions, scores)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    detector.save(args.output)
    print(json.dumps(metrics, indent=2))
    print(f"saved model to {args.output}")


if __name__ == "__main__":
    main()
