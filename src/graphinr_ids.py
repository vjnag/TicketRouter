"""GraphINR-IDS: benign-only graph-temporal flow reconstruction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch import Tensor, nn


@dataclass(frozen=True)
class GraphINRConfig:
    """Model and training configuration."""

    spectral_dim: int = 32
    temporal_frequencies: int = 16
    hidden_width: int = 256
    hidden_layers: int = 6
    omega0: float = 30.0
    use_hfd: bool = True
    use_gcm: bool = True
    hfd_width: int = 64
    gcm_width: int = 128
    epochs: int = 50
    batch_size: int = 1024
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    lambda_weight: float = 1e-4
    lambda_compactness: float = 0.1
    target_fpr: float = 0.05
    seed: int = 42


class FeatureScaler:
    """Min-max scaler fitted on benign training data."""

    def __init__(self) -> None:
        self.minimum: np.ndarray | None = None
        self.range: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> "FeatureScaler":
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("Feature values must be a non-empty 2-D array")
        if not np.isfinite(values).all():
            raise ValueError("Feature values must be finite")
        self.minimum = values.min(axis=0)
        span = values.max(axis=0) - self.minimum
        self.range = np.where(span > 0, span, 1.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.minimum is None or self.range is None:
            raise RuntimeError("FeatureScaler has not been fitted")
        if values.ndim != 2 or values.shape[1] != len(self.minimum):
            raise ValueError("Feature values have an unexpected shape")
        if not np.isfinite(values).all():
            raise ValueError("Feature values must be finite")
        return np.clip((values - self.minimum) / self.range, 0.0, 1.0)


class TemporalEncoder:
    """Sinusoidal encoding of capture time."""

    def __init__(self, frequency_count: int = 16) -> None:
        self.frequency_count = frequency_count
        self.minimum: float | None = None
        self.range: float | None = None
        self.frequencies = np.geomspace(1.0, 10_000.0, frequency_count, dtype=np.float64)

    def fit(self, timestamps: np.ndarray) -> "TemporalEncoder":
        if timestamps.ndim != 1 or timestamps.size == 0:
            raise ValueError("Timestamps must be a non-empty 1-D array")
        if not np.isfinite(timestamps).all():
            raise ValueError("Timestamps must be finite")
        self.minimum = float(timestamps.min())
        span = float(timestamps.max() - timestamps.min())
        self.range = span if span > 0 else 1.0
        return self

    def transform(self, timestamps: np.ndarray) -> np.ndarray:
        if self.minimum is None or self.range is None:
            raise RuntimeError("TemporalEncoder has not been fitted")
        if timestamps.ndim != 1:
            raise ValueError("Timestamps must be a 1-D array")
        if not np.isfinite(timestamps).all():
            raise ValueError("Timestamps must be finite")
        normalized = (timestamps - self.minimum) / self.range
        phase = 2.0 * np.pi * normalized[:, None] * self.frequencies[None, :]
        return np.concatenate((np.sin(phase), np.cos(phase)), axis=1).astype(np.float32)


class SpectralGraphEncoder:
    """Laplacian-eigenvector coordinate for source-destination pairs."""

    def __init__(self, spectral_dim: int = 32) -> None:
        self.spectral_dim = spectral_dim
        self.nodes: list[str] = []
        self.node_to_index: dict[str, int] = {}
        self.embedding: np.ndarray | None = None
        self.edge_index: np.ndarray | None = None

    def fit(self, sources: np.ndarray, destinations: np.ndarray) -> "SpectralGraphEncoder":
        if sources.shape != destinations.shape or sources.ndim != 1 or sources.size == 0:
            raise ValueError("Sources and destinations must be equally sized 1-D arrays")
        endpoints = sorted(set(sources.tolist()) | set(destinations.tolist()))
        self.nodes = endpoints
        self.node_to_index = {node: index for index, node in enumerate(endpoints)}
        node_count = len(endpoints)

        adjacency = np.zeros((node_count, node_count), dtype=np.float64)
        for source, destination in zip(sources, destinations):
            adjacency[self.node_to_index[source], self.node_to_index[destination]] += 1.0
        adjacency = (adjacency + adjacency.T) / 2.0

        degree = adjacency.sum(axis=1)
        inverse_sqrt_degree = np.zeros_like(degree)
        nonzero = degree > 0
        inverse_sqrt_degree[nonzero] = 1.0 / np.sqrt(degree[nonzero])
        laplacian = np.eye(node_count) - inverse_sqrt_degree[:, None] * adjacency * inverse_sqrt_degree[None, :]

        eigen_count = min(self.spectral_dim, max(node_count - 1, 0))
        if eigen_count:
            _, eigenvectors = np.linalg.eigh(laplacian)
            eigenvectors = eigenvectors[:, 1 : eigen_count + 1]
            for column in range(eigenvectors.shape[1]):
                pivot = int(np.argmax(np.abs(eigenvectors[:, column])))
                if eigenvectors[pivot, column] < 0:
                    eigenvectors[:, column] *= -1.0
        else:
            eigenvectors = np.empty((node_count, 0), dtype=np.float64)

        embedding = np.zeros((node_count, self.spectral_dim), dtype=np.float32)
        embedding[:, : eigenvectors.shape[1]] = eigenvectors
        self.embedding = embedding

        unique_edges = sorted(set(zip(sources.tolist(), destinations.tolist())))
        self.edge_index = np.asarray(
            [[self.node_to_index[source], self.node_to_index[destination]] for source, destination in unique_edges],
            dtype=np.int64,
        ).T
        return self

    def transform(self, sources: np.ndarray, destinations: np.ndarray) -> np.ndarray:
        if self.embedding is None:
            raise RuntimeError("SpectralGraphEncoder has not been fitted")
        if sources.shape != destinations.shape or sources.ndim != 1:
            raise ValueError("Sources and destinations must be equally sized 1-D arrays")
        source_embedding = np.vstack(
            [
                self.embedding[self.node_to_index[source]]
                if source in self.node_to_index
                else np.zeros(self.spectral_dim)
                for source in sources
            ]
        )
        destination_embedding = np.vstack(
            [self.embedding[self.node_to_index.get(destination, -1)] if destination in self.node_to_index
             else np.zeros(self.spectral_dim)
             for destination in destinations]
        )
        return np.concatenate(
            (source_embedding, destination_embedding, source_embedding * destination_embedding),
            axis=1,
        ).astype(np.float32)


class SIRENLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, omega0: float, first: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.omega0 = omega0
        bound = 1.0 / input_dim if first else np.sqrt(6.0 / input_dim) / omega0
        nn.init.uniform_(self.linear.weight, -bound, bound)
        nn.init.zeros_(self.linear.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.sin(self.omega0 * self.linear(inputs))


class SIRENBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_width: int,
        hidden_layers: int,
        omega0: float,
        context_dim: int = 0,
    ) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be at least 1")
        layers = [SIRENLayer(input_dim, hidden_width, omega0, first=True)]
        layers.extend(SIRENLayer(hidden_width, hidden_width, omega0) for _ in range(hidden_layers - 1))
        self.layers = nn.ModuleList(layers)
        self.output = nn.Linear(hidden_width, output_dim)
        self.context_dim = context_dim
        if context_dim:
            self.scale = nn.ModuleList(nn.Linear(context_dim, hidden_width) for _ in layers)
            self.shift = nn.ModuleList(nn.Linear(context_dim, hidden_width) for _ in layers)
            for scale, shift in zip(self.scale, self.shift):
                nn.init.zeros_(scale.weight)
                nn.init.zeros_(scale.bias)
                nn.init.zeros_(shift.weight)
                nn.init.zeros_(shift.bias)

    def forward(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        hidden = inputs
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden)
            if context is not None:
                scale = 1.0 + 0.1 * torch.tanh(self.scale[index](context))
                shift = 0.1 * torch.tanh(self.shift[index](context))
                hidden = scale * hidden + shift
        return self.output(hidden)


class GraphContext(nn.Module):
    """Two-layer graph-attention-style context over spectral embeddings."""

    def __init__(self, spectral_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.first = nn.Linear(spectral_dim, hidden_dim)
        self.second = nn.Linear(hidden_dim, hidden_dim)
        self.attention = nn.Linear(hidden_dim, 1, bias=False)
        self.edge_index: Tensor | None = None

    def set_edges(self, edge_index: np.ndarray, node_count: int) -> None:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, E)")
        self.edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        self.node_count = node_count

    def _aggregate(self, features: Tensor) -> Tensor:
        if self.edge_index is None:
            raise RuntimeError("GraphContext edges have not been set")
        source, destination = self.edge_index
        source_features = features[source]
        scores = self.attention(source_features).squeeze(-1)
        maximum = torch.full((self.node_count,), -torch.inf, device=features.device)
        maximum.scatter_reduce_(0, destination, scores, reduce="amax", include_self=True)
        weights = torch.exp(scores - maximum[destination])
        denominator = torch.zeros((self.node_count,), device=features.device)
        denominator.index_add_(0, destination, weights)
        weights = weights / denominator[destination].clamp_min(1e-12)
        aggregated = torch.zeros((self.node_count, features.shape[1]), device=features.device)
        aggregated.index_add_(0, destination, source_features * weights[:, None])
        return aggregated

    def forward(self, embeddings: Tensor) -> Tensor:
        hidden = torch.relu(self.first(embeddings))
        hidden = hidden + self._aggregate(hidden)
        hidden = torch.relu(self.second(hidden))
        return hidden + self._aggregate(hidden)


class HierarchicalFrequencyDecomposition(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        width: int,
        gate_width: int,
        hidden_layers: int,
        context_dim: int = 0,
    ) -> None:
        super().__init__()
        self.low = SIRENBackbone(input_dim, output_dim, width, hidden_layers, 10.0, context_dim=context_dim)
        self.high = SIRENBackbone(input_dim, output_dim, width, hidden_layers, 60.0, context_dim=context_dim)
        self.gate = nn.Sequential(
            nn.Linear(input_dim, gate_width),
            nn.ReLU(),
            nn.Linear(gate_width, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, inputs: Tensor, context: Tensor | None = None) -> Tensor:
        gate = self.gate(inputs)
        return gate * self.low(inputs, context) + (1.0 - gate) * self.high(inputs, context)


class GraphINRNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, config: GraphINRConfig) -> None:
        super().__init__()
        self.use_gcm = config.use_gcm
        self.use_hfd = config.use_hfd
        context_dim = 2 * config.gcm_width if config.use_gcm else 0
        if config.use_gcm:
            self.graph_context = GraphContext(config.spectral_dim, config.gcm_width)
        if config.use_hfd:
            self.reconstruction = HierarchicalFrequencyDecomposition(
                input_dim,
                output_dim,
                config.hidden_width,
                config.hfd_width,
                config.hidden_layers,
                context_dim=context_dim,
            )
        else:
            self.reconstruction = SIRENBackbone(
                input_dim,
                output_dim,
                config.hidden_width,
                config.hidden_layers,
                config.omega0,
                context_dim=context_dim,
            )

    def set_graph(self, embedding: np.ndarray, edge_index: np.ndarray) -> None:
        if self.use_gcm:
            reserved_node = np.zeros((1, embedding.shape[1]), dtype=np.float32)
            self.graph_embedding = torch.as_tensor(np.vstack((embedding, reserved_node)), dtype=torch.float32)
            self.graph_context.set_edges(edge_index, len(self.graph_embedding))

    def forward(self, inputs: Tensor, source_index: Tensor, destination_index: Tensor) -> Tensor:
        context = None
        if self.use_gcm:
            graph_context = self.graph_context(self.graph_embedding.to(inputs.device))
            context = torch.cat((graph_context[source_index], graph_context[destination_index]), dim=1)
        return self.reconstruction(inputs, context)


class GraphINRIDS:
    """Fit and score flow metadata using a continuous benign reconstruction field."""

    def __init__(
        self,
        config: GraphINRConfig | None = None,
        feature_columns: list[str] | None = None,
        source_column: str = "src_ip",
        destination_column: str = "dst_ip",
        timestamp_column: str = "timestamp",
        benign_label: Any = 0,
    ) -> None:
        self.config = config or GraphINRConfig()
        self.feature_columns = feature_columns
        self.source_column = source_column
        self.destination_column = destination_column
        self.timestamp_column = timestamp_column
        self.benign_label = benign_label
        self.scaler = FeatureScaler()
        self.temporal_encoder = TemporalEncoder(self.config.temporal_frequencies)
        self.graph_encoder = SpectralGraphEncoder(self.config.spectral_dim)
        self.model: GraphINRNetwork | None = None
        self.residual_mean: np.ndarray | None = None
        self.residual_std: np.ndarray | None = None
        self.threshold: float | None = None

    @staticmethod
    def _timestamps(frame: pd.DataFrame, column: str) -> np.ndarray:
        values = frame[column]
        if np.issubdtype(values.dtype, np.datetime64):
            return values.astype("int64").to_numpy(dtype=np.float64) / 1e9
        if pd.api.types.is_numeric_dtype(values):
            return values.to_numpy(dtype=np.float64)
        return pd.to_datetime(values, errors="raise").astype("int64").to_numpy(dtype=np.float64) / 1e9

    def _resolve_features(self, frame: pd.DataFrame) -> list[str]:
        if self.feature_columns is not None:
            missing = set(self.feature_columns) - set(frame.columns)
            if missing:
                raise ValueError(f"Missing feature columns: {sorted(missing)}")
            return list(self.feature_columns)
        excluded = {self.source_column, self.destination_column, self.timestamp_column, "label"}
        columns = [
            column
            for column in frame.columns
            if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
        ]
        if not columns:
            raise ValueError("No numeric feature columns were found")
        self.feature_columns = columns
        return columns

    def _prepare(
        self, frame: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feature_columns = self._resolve_features(frame)
        missing = {
            self.source_column,
            self.destination_column,
            self.timestamp_column,
        } - set(frame.columns)
        if missing:
            raise ValueError(f"Missing metadata columns: {sorted(missing)}")
        features = frame[feature_columns].to_numpy(dtype=np.float64)
        sources = frame[self.source_column].astype(str).to_numpy()
        destinations = frame[self.destination_column].astype(str).to_numpy()
        timestamps = self._timestamps(frame, self.timestamp_column)
        source_indices = np.asarray(
            [self.graph_encoder.node_to_index.get(source, len(self.graph_encoder.nodes)) for source in sources],
            dtype=np.int64,
        )
        destination_indices = np.asarray(
            [
                self.graph_encoder.node_to_index.get(destination, len(self.graph_encoder.nodes))
                for destination in destinations
            ],
            dtype=np.int64,
        )
        return features, sources, destinations, timestamps, source_indices, destination_indices

    def _coordinates(
        self, frame: pd.DataFrame, *, normalized_features: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        features, sources, destinations, timestamps, source_indices, destination_indices = self._prepare(frame)
        normalized = features if normalized_features else self.scaler.transform(features)
        graph_coordinates = self.graph_encoder.transform(sources, destinations)
        temporal_coordinates = self.temporal_encoder.transform(timestamps)
        coordinates = np.concatenate((graph_coordinates, temporal_coordinates, normalized), axis=1)
        return (
            torch.as_tensor(coordinates, dtype=torch.float32),
            torch.as_tensor(source_indices, dtype=torch.long),
            torch.as_tensor(destination_indices, dtype=torch.long),
            torch.as_tensor(normalized, dtype=torch.float32),
        )

    def fit(
        self,
        training: pd.DataFrame,
        validation: pd.DataFrame,
        calibration: pd.DataFrame,
    ) -> "GraphINRIDS":
        """Fit exclusively from benign training, validation and calibration flows."""
        if training.empty or validation.empty or calibration.empty:
            raise ValueError("Training, validation and calibration partitions must be non-empty")
        for name, partition in (
            ("training", training),
            ("validation", validation),
            ("calibration", calibration),
        ):
            if "label" in partition.columns and not (
                partition["label"].astype(str) == str(self.benign_label)
            ).all():
                raise ValueError(f"The {name} partition must contain benign flows only")
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        feature_columns = self._resolve_features(training)
        training_features, sources, destinations, timestamps, _, _ = self._prepare(training)
        self.scaler.fit(training_features)
        self.temporal_encoder.fit(timestamps)
        self.graph_encoder.fit(sources, destinations)

        input_dim = 3 * self.config.spectral_dim + 2 * self.config.temporal_frequencies + len(feature_columns)
        self.model = GraphINRNetwork(input_dim, len(feature_columns), self.config)
        if self.graph_encoder.embedding is None or self.graph_encoder.edge_index is None:
            raise RuntimeError("Graph encoder did not produce a graph")
        self.model.set_graph(self.graph_encoder.embedding, self.graph_encoder.edge_index)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        coordinates, source_indices, destination_indices, targets = self._coordinates(training)
        dataset_size = len(training)
        generator = torch.Generator().manual_seed(self.config.seed)

        self.model.train()
        for _ in range(self.config.epochs):
            permutation = torch.randperm(dataset_size, generator=generator)
            for start in range(0, dataset_size, self.config.batch_size):
                batch = permutation[start : start + self.config.batch_size]
                optimizer.zero_grad(set_to_none=True)
                reconstruction = self.model(coordinates[batch], source_indices[batch], destination_indices[batch])
                residual = reconstruction - targets[batch]
                huber = nn.functional.huber_loss(reconstruction, targets[batch], delta=1.0)
                weight_penalty = sum(
                    parameter.square().sum() / parameter.numel()
                    for parameter in self.model.parameters()
                    if parameter.ndim >= 2
                )
                compactness = torch.var(residual.square().mean(dim=1), unbiased=False)
                loss = (
                    huber
                    + self.config.lambda_weight * weight_penalty
                    + self.config.lambda_compactness * compactness
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

        validation_residuals = self._residuals(validation)
        self.residual_mean = validation_residuals.mean(axis=0)
        self.residual_std = validation_residuals.std(axis=0)
        calibration_scores = self.score(calibration)
        self.threshold = float(np.quantile(calibration_scores, 1.0 - self.config.target_fpr))
        return self

    def _residuals(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("GraphINRIDS has not been fitted")
        coordinates, source_indices, destination_indices, targets = self._coordinates(frame)
        self.model.eval()
        with torch.no_grad():
            reconstruction = self.model(coordinates, source_indices, destination_indices)
        return (targets - reconstruction).square().numpy()

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if self.residual_mean is None or self.residual_std is None:
            raise RuntimeError("Residual statistics have not been fitted")
        residuals = self._residuals(frame)
        standardized = (residuals - self.residual_mean) / np.maximum(self.residual_std, 1e-6)
        top_count = max(1, len(self.feature_columns or []) // 4)
        return np.partition(standardized, -top_count, axis=1)[:, -top_count:].mean(axis=1)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("GraphINRIDS has not been fitted")
        return self.score(frame) > self.threshold

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        scores = self.score(frame)
        result = frame.copy()
        result["anomaly_score"] = scores
        result["is_attack"] = scores > self.threshold
        return result

    def save(self, path: str | Path) -> None:
        if self.model is None or self.residual_mean is None or self.residual_std is None or self.threshold is None:
            raise RuntimeError("GraphINRIDS has not been fitted")
        if self.graph_encoder.embedding is None or self.graph_encoder.edge_index is None:
            raise RuntimeError("Graph encoder state is missing")
        if self.scaler.minimum is None or self.scaler.range is None:
            raise RuntimeError("Feature scaler state is missing")
        if self.temporal_encoder.minimum is None or self.temporal_encoder.range is None:
            raise RuntimeError("Temporal encoder state is missing")
        payload = {
            "config": asdict(self.config),
            "feature_columns": self.feature_columns,
            "source_column": self.source_column,
            "destination_column": self.destination_column,
            "timestamp_column": self.timestamp_column,
            "benign_label": self.benign_label,
            "nodes": self.graph_encoder.nodes,
            "graph_embedding": self.graph_encoder.embedding,
            "edge_index": self.graph_encoder.edge_index,
            "feature_minimum": self.scaler.minimum,
            "feature_range": self.scaler.range,
            "time_minimum": self.temporal_encoder.minimum,
            "time_range": self.temporal_encoder.range,
            "residual_mean": self.residual_mean,
            "residual_std": self.residual_std,
            "threshold": self.threshold,
            "model_state": self.model.state_dict(),
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "GraphINRIDS":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        detector = cls(
            config=GraphINRConfig(**payload["config"]),
            feature_columns=payload["feature_columns"],
            source_column=payload["source_column"],
            destination_column=payload["destination_column"],
            timestamp_column=payload["timestamp_column"],
            benign_label=payload["benign_label"],
        )
        detector.graph_encoder.nodes = payload["nodes"]
        detector.graph_encoder.node_to_index = {
            node: index for index, node in enumerate(payload["nodes"])
        }
        detector.graph_encoder.embedding = payload["graph_embedding"]
        detector.graph_encoder.edge_index = payload["edge_index"]
        detector.scaler.minimum = payload["feature_minimum"]
        detector.scaler.range = payload["feature_range"]
        detector.temporal_encoder.minimum = payload["time_minimum"]
        detector.temporal_encoder.range = payload["time_range"]
        detector.residual_mean = payload["residual_mean"]
        detector.residual_std = payload["residual_std"]
        detector.threshold = payload["threshold"]
        input_dim = (
            3 * detector.config.spectral_dim
            + 2 * detector.config.temporal_frequencies
            + len(detector.feature_columns or [])
        )
        detector.model = GraphINRNetwork(input_dim, len(detector.feature_columns or []), detector.config)
        detector.model.set_graph(detector.graph_encoder.embedding, detector.graph_encoder.edge_index)
        detector.model.load_state_dict(payload["model_state"])
        detector.model.eval()
        return detector


def evaluation_metrics(labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Return the thresholded and ranking metrics used by the paper."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "false_positive_rate": float(np.mean(predictions[labels == 0])),
    }
