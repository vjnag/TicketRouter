# GraphINR-IDS reproduction

This repository includes a reproducible implementation of the core GraphINR-IDS design from
*GraphINR-IDS: Graph-Topology-Aware implicit neural reconstruction for zero-day intrusion detection
in encrypted network traffic*.

The implementation is intentionally separate from the existing TicketRouter example. It provides:

- benign-only fitting on disjoint training, validation and calibration partitions;
- Laplacian spectral coordinates for source/destination endpoints;
- sinusoidal capture-time coordinates;
- a SIREN reconstruction network;
- optional graph-conditioned modulation and hierarchical frequency decomposition;
- per-feature residual standardisation and top-k anomaly scoring;
- a benign quantile threshold;
- model persistence and a CSV-based command-line workflow.

## Offline smoke run

The demo creates a synthetic flow dataset, trains a small model, evaluates it, and saves the fitted
detector. It does not require a downloaded dataset.

```bash
python -m scripts.demo_graphinr_ids --rows 1200 --output models/graphinr_ids_demo.pt
```

The demo reports accuracy, precision, recall, F1, AUROC, AUPRC and false-positive rate.

## Train on a flow CSV

```bash
python -m scripts.run_graphinr_ids data/flows.csv \
  --label-column label \
  --benign-label normal \
  --source-column src_ip \
  --destination-column dst_ip \
  --timestamp-column timestamp \
  --output models/graphinr_ids.pt \
  --metrics metrics/graphinr_ids.json
```

The input must contain:

- a source endpoint column;
- a destination endpoint column;
- a numeric or parseable timestamp column;
- a label column;
- numeric flow features.

When `--feature-columns` is omitted, every numeric column except the endpoint, timestamp and label
columns is used. The command reserves 70% of benign flows for fitting, 10% for residual statistics,
10% for threshold calibration and 10% for held-out evaluation. Attacks are excluded from all fitting
partitions.

Use `--quick` for a small CPU smoke configuration:

```bash
python -m scripts.run_graphinr_ids data/flows.csv --quick --benign-label normal
```

The default configuration matches the paper's main architecture and 50-epoch training schedule,
so it is intended for a machine capable of a full reproduction rather than CI.

## Programmatic API

```python
from src.graphinr_ids import GraphINRIDS

detector = GraphINRIDS(
    source_column="src_ip",
    destination_column="dst_ip",
    timestamp_column="timestamp",
    benign_label="normal",
)
detector.fit(training_benign, validation_benign, calibration_benign)

scores = detector.score(test_flows)
predictions = detector.predict(test_flows)
detector.save("models/graphinr_ids.pt")
```

## Reproduction scope

The code reproduces the paper's model and evaluation mechanics, but it does not redistribute
UNSW-NB15 or CIC-IDS2017. Obtain those datasets separately and prepare them as the CSV schema above.
The published numerical results also depend on the paper's exact data partitions, seeds and full
training budget; the included demo validates the pipeline without claiming to reproduce those
reported metrics.

The implementation uses a dense Laplacian eigendecomposition for clarity. The paper's scalable
Lanczos formulation is preferable for graphs with hundreds of thousands or millions of endpoints.
