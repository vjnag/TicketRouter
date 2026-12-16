"""Train and evaluate GraphINR-IDS on a flow-level CSV dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.graphinr_ids import GraphINRConfig, GraphINRIDS, evaluation_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV containing flow metadata and labels")
    parser.add_argument("--output", type=Path, default=Path("models/graphinr_ids.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("metrics/graphinr_ids.json"))
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--benign-label", default="0")
    parser.add_argument("--source-column", default="src_ip")
    parser.add_argument("--destination-column", default="dst_ip")
    parser.add_argument("--timestamp-column", default="timestamp")
    parser.add_argument("--feature-columns", help="Comma-separated feature columns; defaults to numeric columns")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--quick", action="store_true", help="Use a small model for a fast smoke run")
    return parser.parse_args()


def split_benign(
    benign: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Index]:
    shuffled = benign.sample(frac=1.0, random_state=seed)
    training_end = int(0.7 * len(shuffled))
    validation_end = int(0.8 * len(shuffled))
    calibration_end = int(0.9 * len(shuffled))
    training = shuffled.iloc[:training_end]
    validation = shuffled.iloc[training_end:validation_end]
    calibration = shuffled.iloc[validation_end:calibration_end]
    return training, validation, calibration, shuffled.index[:calibration_end]


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input)
    if args.label_column not in frame.columns:
        raise ValueError(f"Missing label column: {args.label_column}")

    benign_values = frame[args.label_column].astype(str)
    benign = frame[benign_values == str(args.benign_label)].copy()
    if len(benign) < 10:
        raise ValueError("At least 10 benign flows are required")

    training, validation, calibration, fitted_indices = split_benign(benign, args.seed)
    test = frame.drop(index=fitted_indices)
    feature_columns = (
        [column.strip() for column in args.feature_columns.split(",")]
        if args.feature_columns
        else None
    )
    config = GraphINRConfig(seed=args.seed, epochs=args.epochs)
    if args.quick:
        config = GraphINRConfig(
            hidden_width=32,
            hidden_layers=2,
            epochs=min(args.epochs, 8),
            batch_size=128,
            learning_rate=5e-4,
            use_hfd=False,
            use_gcm=False,
            seed=args.seed,
        )

    detector = GraphINRIDS(
        config=config,
        feature_columns=feature_columns,
        source_column=args.source_column,
        destination_column=args.destination_column,
        timestamp_column=args.timestamp_column,
        benign_label=args.benign_label,
    )
    detector.fit(training, validation, calibration)
    if test.empty:
        raise ValueError("No held-out flows are available for evaluation")
    labels = (frame.loc[test.index, args.label_column].astype(str) != str(args.benign_label)).to_numpy(dtype=np.int64)
    scores = detector.score(test)
    predictions = scores > detector.threshold
    metrics = evaluation_metrics(labels, predictions, scores)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    detector.save(args.output)
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"saved model to {args.output}")


if __name__ == "__main__":
    main()
