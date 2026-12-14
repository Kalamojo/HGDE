import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim import Optimizer
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import AgglomerativeClustering
from pathlib import Path
from PIL import Image as PILImage
import io
from tqdm import tqdm
from pydantic import BaseModel
from typing import Optional
from src.utils.models.neural_nets import JohnNet, JayNet, SparseAutoencoder, GraphNeuralNet
from src.utils.models.llm import ModelSpec, BedrockClient, Image, Text, Item, Grouping
from src.utils.modality import Modality
from src.utils.clusterings import Clusterer
from src.utils.data.benchmarks import Benchmark, EmbeddingBenchmark, ModalityBenchmark
from src.utils.data.datasets import ContrastiveDataset, TripletDataset
from src.utils.eval import ClusterEval, TripletEval
from src.utils.predictions import Predictions


class EmbeddingAdapter:
    """Base class for Human Guided Dynamic Embedding (HGDE) Adapation methods
    
    Takes a collection of datapoints and transforms them into representations that ideally naturally partition into desired clusters. Each method is designed to learn these representations with minimal examples of items that should be together, or should be apart.

    Consumers:

    `ClusterState` -> used as the main manipulator of HGDE state
                   -> powers all metrics
    """
    def __init__(self, verbose: bool):
        self.verbose = verbose
        self.predictions = Predictions()
    
    def setup_predictions(self, benchmark: Benchmark):
        pass;
    
    def learn(self, eval: ClusterEval) -> Optional[list[float]]:
        pass;
    
    def predict(self, benchmark: Benchmark) -> NDArray[np.int_]:
        pass;

class NNAdapter(EmbeddingAdapter):
    def __init__(
        self, clusterer: Clusterer, epochs: int, model: nn.Module, optimizer: Optimizer, verbose: bool = True
    ):
        super().__init__(verbose)
        self.clusterer = clusterer
        self.epochs = epochs
        self.model = model
        self.optimizer = optimizer
    
    def setup_predictions(self, benchmark: EmbeddingBenchmark):
        if benchmark.embeddings is None:
            raise ValueError("Benchmark embeddings must be initialized to setup Adapter predictions")

        initial_embeddings = benchmark.embeddings
        pred_labels = self.clusterer.run(initial_embeddings)
        self.predictions.update_labels(pred_labels)
        self.predictions.update_embeddings(initial_embeddings)   # scored by test_pair_auc; needed by ContrastiveEval

    def learn(self, eval: ClusterEval) -> list[float]:
        if eval.loader is None:
            if eval.dataset is not None and len(eval.dataset) == 0:
                return []
            raise ValueError("Data loader has not yet been initialized. Perform eval update first")
        
        losses = []
        for epoch in range(self.epochs):
            self.model.train()
            batch_loss = 0.0
            batch_count = 0
            
            tqdm_loader = tqdm(
                enumerate(eval.loader), total=len(eval.loader),
                desc=f"Epoch {epoch+1}", unit="batch", disable=not self.verbose
            )
            for _, batch in tqdm_loader:
                self.optimizer.zero_grad()
                loss = eval.loss(batch, self.embed_call)
                penalty = self.penalty()
                if penalty is not None:
                    #print(loss, penalty)
                    loss += penalty
                loss.backward()
                self.optimizer.step()
                loss_val = loss.item()
                batch_loss += loss_val
                batch_count += 1
                tqdm_loader.set_postfix(loss=loss_val)
            losses.append(batch_loss / batch_count)

        return losses

    def embed_call(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.model(embeddings)

    def penalty(self) -> Optional[torch.Tensor]:
        return None
    
    def predict(self, benchmark: EmbeddingBenchmark) -> NDArray[np.int_]:
        original_embeddings = torch.from_numpy(benchmark.embeddings)
        self.model.eval()
        new_embeddings = self.model(original_embeddings).detach().numpy()
        new_pred_labels = self.clusterer.run(new_embeddings)
        self.predictions.update_labels(new_pred_labels)
        self.predictions.update_embeddings(new_embeddings)

        return new_pred_labels

class JohnAdapter(NNAdapter):
    def __init__(
            self, clusterer: Clusterer, epochs: int, learning_rate: float,
            embeddings: NDArray[np.float64], hidden_size: int = 1024, dropout: float = 0.1,
            l1_reg: float = 0.0001, verbose: bool = True
    ):
        if embeddings is None:
            raise ValueError("Embedding dimensions must be known to create Adapter")
        
        model = JohnNet(embeddings.shape[1], hidden_size, dropout) # MLP with architecture described in paper
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.l1_reg = l1_reg
        super().__init__(clusterer, epochs, model, optimizer, verbose)

    # use l1 norm to push unimportant features to 0
    def penalty(self) -> torch.Tensor:
        l1_norm = sum(p.abs().sum() for name, p in self.model.named_parameters() if 'bias' not in name)
        return self.l1_reg * l1_norm

class ProjectionAdapter(NNAdapter):
    def __init__(
            self, clusterer: Clusterer, epochs: int, learning_rate: float,
            embeddings: NDArray[np.float64], hidden_size: int = 1024, dropout: float = 0.1,
            l1_reg: float = 0.0001, verbose: bool = True
    ):
        if embeddings is None:
            raise ValueError("Embedding dimensions must be known to create Adapter")
        self.ind1 = None
        self.ind2 = None
        self.closer = None
        self.projections = None
        self.directions = 0
        self._applied_directions = set()
        self._direction_units = []
        self.projection_matrix = None

        model = JohnNet(embeddings.shape[1], hidden_size, dropout)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.l1_reg = l1_reg
        super().__init__(clusterer, epochs, model, optimizer, verbose)

    # Scale each embedding to unit length; clamp the norm to avoid division by zero.
    @staticmethod
    def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return x / norm.clamp_min(eps)

    def embed_call(self, embeddings: torch.Tensor, ind1: torch.Tensor,
                   ind2: torch.Tensor, closer: torch.Tensor) -> torch.Tensor:
        """Apply pairwise feedback to a learned linear projection and encode both items."""
        # Start with the identity matrix so feedback changes embeddings only when applied.
        if self.projection_matrix is None:
            self.projection_matrix = torch.eye(
                embeddings.shape[1], device=embeddings.device, dtype=embeddings.dtype
            )

        # Projection updates do not require gradients and only need to run once per feedback.
        with torch.no_grad():
            for first, second, is_closer in zip(ind1, ind2, closer):
                i = int(first.item())
                j = int(second.item())
                positive = bool(is_closer.item())
                key = (i, j, positive)
                if i == j or key in self._applied_directions:
                    continue

                # A sum emphasizes shared features; a difference emphasizes discriminating features.
                if positive:
                    direction = embeddings[i] + embeddings[j]
                else:
                    direction = embeddings[i] - embeddings[j]

                unit = self.normalize(direction)
                norm = torch.linalg.vector_norm(unit)
                if not torch.isfinite(norm) or norm.item() < 1e-6:
                    continue

                # Remove components parallel to earlier directions, preventing duplicate feedback
                # from reinforcing the same feature more than once.
                for existing in self._direction_units:
                    unit = unit - torch.dot(unit, existing) * existing
                unit = self.normalize(unit)
                if torch.linalg.vector_norm(unit).item() < 1e-6:
                    continue

                # Add positive-feedback features or subtract negative-feedback features
                # by updating the corresponding rank-one projection.
                sign = 1.0 if positive else -1.0
                self.projection_matrix = self.projection_matrix + sign * torch.outer(unit, unit)
                self._direction_units.append(unit.detach().clone())
                self._applied_directions.add(key)
                self.directions += 1

        # Project all embeddings, normalize them, and pass each pair through the neural model.
        if self.projection_matrix is None:
            projected = embeddings
        else:
            projected = embeddings @ self.projection_matrix.T
        self.projections = self.normalize(projected)

        return self.model(self.projections[ind1]), self.model(self.projections[ind2])

    def penalty(self) -> torch.Tensor:
        # Sum absolute, non-bias model weights so L1 regularization can encourage sparsity.
        l1_norm = sum(p.abs().sum() for name, p in self.model.named_parameters() if 'bias' not in name)
        return self.l1_reg * l1_norm

    def predict(self, benchmark: EmbeddingBenchmark) -> NDArray[np.int_]:
        # Convert benchmark embeddings to tensors and apply the same learned projection used in training.
        original_embeddings = torch.from_numpy(benchmark.embeddings)
        if self.projection_matrix is None:
            embeddings = original_embeddings
        else:
            matrix = self.projection_matrix.to(original_embeddings.device)
            embeddings = self.normalize(original_embeddings @ matrix.T)

        # Run inference, then cluster and cache the resulting embeddings.
        self.model.eval()
        embeddings = self.model(embeddings).detach().numpy()
        new_pred_labels = self.clusterer.run(embeddings)
        self.predictions.update_labels(new_pred_labels)
        self.predictions.update_embeddings(embeddings)

        return new_pred_labels

class JayAdapter(NNAdapter):
    def __init__(
            self, clusterer: Clusterer, epochs: int, learning_rate: float,
            embeddings: NDArray[np.float64], hidden_size: int = 256,
            scaling_factor: float = 0.1, verbose: bool = True
    ):
        if embeddings is None:
            raise ValueError("Embedding dimensions must be known to create Adapter")
        
        model = JayNet(embeddings.shape[1], hidden_size, scaling_factor)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        super().__init__(clusterer, epochs, model, optimizer, verbose)

class SAEAdapter(NNAdapter):
    def __init__(
            self, clusterer: Clusterer, epochs: int, learning_rate: float,
            embeddings: NDArray[np.float64], hidden_size: int = 3072,
            key_features_size: int = 128, xavier_norm_init: bool = True,
            sparsity_lambda: float = 5e-5, sparsity_target: float = 0.05,
            verbose: bool = True
    ):
        if embeddings is None:
            raise ValueError("Embedding dimensions must be known to create Adapter")

        self.key_features_size = key_features_size
        model = SparseAutoencoder(embeddings.shape[1], hidden_size, self.key_features_size, xavier_norm_init)
        # encoder and deoder should learn faster than adapter
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.sparsity_lambda = sparsity_lambda
        self.sparsity_lambda_key = self.sparsity_lambda ** 0.5
        self.sparsity_target = sparsity_target
        self.cumulative_penalty = torch.tensor(0, dtype=torch.float32)
        super().__init__(clusterer, epochs, model, optimizer, verbose)
    
    def embed_call(self, embeddings: torch.Tensor) -> torch.Tensor:
        #encoded, decoded, adaptation = self.model(embeddings)
        encoded, adaptation, decoded = self.model(embeddings)
        call_penalty = (
            self.reconstruction_penalty(decoded, embeddings) * self.sparsity_lambda_key +
            self.sparsity_penalty(encoded[:, :self.key_features_size], self.sparsity_lambda_key) +
            self.sparsity_penalty(encoded[:, self.key_features_size:], self.sparsity_target)
        )
        self.cumulative_penalty += call_penalty

        #print(encoded[:, :self.key_features_size], self.cumulative_penalty)
        return adaptation
    
    def penalty(self) -> torch.Tensor:
        penalty = self.cumulative_penalty
        self.cumulative_penalty = 0
        return penalty
    
    @staticmethod
    def reconstruction_penalty(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(x_hat, x)
    
    def sparsity_penalty(self, encoded: torch.Tensor, rho: float, epsilon: float = 1e-8) -> torch.Tensor:
        rho_hat = torch.mean(encoded, dim=0)
        rho_hat = torch.clamp(rho_hat, min=epsilon, max=1 - epsilon)
        kl_divergence = rho * torch.log(rho / rho_hat) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))
        sparsity_penalty = torch.sum(kl_divergence)
        return self.sparsity_lambda * sparsity_penalty
    
    def predict(self, benchmark: EmbeddingBenchmark) -> NDArray[np.int_]:
        original_embeddings = torch.from_numpy(benchmark.embeddings)
        self.model.eval()
        #_, _, adaptation = self.model(original_embeddings)
        _, adaptation, _ = self.model(original_embeddings)
        #new_embeddings = encoded[:, :self.key_features_size].detach().numpy()
        new_embeddings = adaptation.detach().numpy()
        new_pred_labels = self.clusterer.run(new_embeddings)
        self.predictions.update_labels(new_pred_labels)
        self.predictions.update_embeddings(new_embeddings)

        return new_pred_labels

'''
    Neural-network supervised baseline trained on the benchmark's non-test labels.
'''
class SupervisedClassifierAdapter(EmbeddingAdapter):
    """MLP classifier trained on the benchmark's non-test labels.

    This adapter provides a supervised baseline: it converts the benchmark's
    string labels to class IDs, trains an MLP on embeddings outside the test
    set, and predicts a class for every embedding in the benchmark.
    """

    def __init__(self, epochs: int = 100, learning_rate: float = 1e-3,
                 hidden_size: int = 256, verbose: bool = True):
        super().__init__(verbose)
        # Training duration and the size of the MLP's hidden layers.
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        # Populated once setup_predictions builds and trains the model.
        self.classifier: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None

    def setup_predictions(self, benchmark: EmbeddingBenchmark):
        if benchmark.embeddings is None:
            raise ValueError("Benchmark embeddings must be initialized to setup Adapter predictions")

        # CrossEntropyLoss requires integer class IDs instead of string labels.
        label_to_id = {label: index for index, label in enumerate(benchmark.unique_labels)}
        labels = np.asarray([label_to_id[label] for label in benchmark.true_labels], dtype=np.int64)

        # Train only on non-test items when a test mask is available, while
        # retaining support for benchmarks that do not define a test split.
        test_mask = getattr(benchmark, "test_mask", None)
        train_mask = np.ones(len(labels), dtype=bool) if test_mask is None else ~test_mask
        if not np.any(train_mask):
            raise ValueError("At least one non-test item is required to train the classifier")
        if np.unique(labels[train_mask]).size < 2:
            raise ValueError("At least two classes must be represented among non-test items")

        train_embeddings = torch.as_tensor(benchmark.embeddings[train_mask], dtype=torch.float32)
        train_labels = torch.as_tensor(labels[train_mask], dtype=torch.long)
        n_classes = len(benchmark.unique_labels)
        input_size = benchmark.embeddings.shape[1]

        # The network maps each embedding to one logit per benchmark class.
        self.classifier = nn.Sequential(
            nn.Linear(input_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_size // 2, n_classes),
        )
        self.optimizer = optim.Adam(self.classifier.parameters(), lr=self.learning_rate)

        # Optimize the classifier with full-batch cross-entropy training.
        self.classifier.train()
        criterion = nn.CrossEntropyLoss()
        for _ in range(self.epochs):
            self.optimizer.zero_grad()
            loss = criterion(self.classifier(train_embeddings), train_labels)
            loss.backward()
            self.optimizer.step()

        # Generate and store predictions for the complete benchmark.
        self.predict(benchmark)

    def learn(self, eval: ClusterEval) -> list[float]:
        # This baseline learns only during setup and does not perform feedback updates.
        _ = eval
        return []

    def predict(self, benchmark: EmbeddingBenchmark) -> NDArray[np.int_]:
        if benchmark.embeddings is None:
            raise ValueError("Benchmark embeddings must be initialized to make predictions")
        if self.classifier is None:
            raise ValueError("Classifier must be trained before calling predict")

        embeddings = torch.as_tensor(benchmark.embeddings, dtype=torch.float32)
        self.classifier.eval()
        with torch.no_grad():
            # The highest-logit class becomes the predicted integer label.
            pred_labels = self.classifier(embeddings).argmax(dim=1).cpu().numpy().astype(np.int_)

        # Keep both the labels and source embeddings available to downstream code.
        self.predictions.update_labels(pred_labels)
        self.predictions.update_embeddings(benchmark.embeddings)
        return pred_labels

'''
    Neural-network baseline that learns pair similarity from user feedback, then reclusters the items.
'''
class PairwiseClassifierAdapter(EmbeddingAdapter):
    """Learns pair similarity with an MLP, then groups items using predicted similarities."""

    def __init__(self, clusterer: Clusterer, epochs: int = 100,
                 learning_rate: float = 1e-3, hidden_size: int = 128, verbose: bool = True):
        super().__init__(verbose)
        self.clusterer = clusterer
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        # Preserve the number of clusters implied by the benchmark labels.
        self.n_clusters: Optional[int] = None
        # The MLP predicts whether a pair of embeddings belongs together.
        self.classifier: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.is_fitted = False
        # Store embeddings once so later feedback can be converted into pair features.
        self.embedding_matrix: Optional[NDArray[np.float64]] = None

    def setup_predictions(self, benchmark: EmbeddingBenchmark):
        if benchmark.embeddings is None:
            raise ValueError("Benchmark embeddings must be initialized to setup Adapter predictions")
        if len(benchmark.unique_labels) < 2:
            raise ValueError("At least two benchmark classes are required for hierarchical clustering")

        # Establish the target cluster count and a baseline clustering before feedback arrives.
        self.n_clusters = len(benchmark.unique_labels)
        self.embedding_matrix = benchmark.embeddings
        pred_labels = self.clusterer.run(benchmark.embeddings)
        self.predictions.update_labels(pred_labels)
        self.predictions.update_embeddings(benchmark.embeddings)

    @staticmethod
    def _pair_features(
        embeddings: NDArray[np.float64], pairs: NDArray[np.int_]
    ) -> NDArray[np.float64]:
        # Absolute differences capture dissimilarity and elementwise products capture similarity.
        first = embeddings[pairs[:, 0]]
        second = embeddings[pairs[:, 1]]
        return np.concatenate((np.abs(first - second), first * second), axis=1)

    def learn(self, eval: ClusterEval) -> list[float]:
        dataset = eval.dataset
        if dataset is None or self.embedding_matrix is None:
            raise ValueError("Feedback data must be initialized before training the classifier")

        # Convert user feedback into pair indices and binary labels: 1 means similar, 0 means different.
        if isinstance(dataset, ContrastiveDataset):
            pairs = [(first, second) for first, second, _ in dataset.pairs]
            targets = [int(closer) for _, _, closer in dataset.pairs]
        elif isinstance(dataset, TripletDataset):
            pairs = []
            targets = []
            for anchor, positive, negative in dataset.triplets:
                # Each triplet adds one positive pair and one negative pair for the MLP.
                pairs.extend(((anchor, positive), (anchor, negative)))
                targets.extend((1, 0))
        else:
            raise TypeError("Pairwise classifier requires contrastive or triplet feedback")

        if not pairs:
            return []

        pair_indices = np.asarray(pairs, dtype=np.int_)
        pair_labels = np.asarray(targets, dtype=np.int_)
        # Training requires examples from both classes; otherwise the baseline clustering remains unchanged.
        if np.unique(pair_labels).size < 2:
            if self.verbose and not self.is_fitted:
                print("Pairwise classifier needs both same- and different-class feedback; keeping the current clustering.")
            return []

        # Build fixed-length features from every feedback pair for neural-network training.
        features = np.asarray(self._pair_features(self.embedding_matrix, pair_indices), dtype=np.float32)
        feature_tensor = torch.as_tensor(features)
        label_tensor = torch.as_tensor(pair_labels, dtype=torch.long)
        if self.classifier is None:
            # Create a small MLP on the first training call, with two similarity outputs.
            self.classifier = nn.Sequential(
                nn.Linear(features.shape[1], self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, self.hidden_size // 2),
                nn.ReLU(),
                nn.Linear(self.hidden_size // 2, 2),
            )
            self.optimizer = optim.Adam(self.classifier.parameters(), lr=self.learning_rate)

        criterion = nn.CrossEntropyLoss()
        losses = []
        self.classifier.train()
        for _ in range(self.epochs):
            self.optimizer.zero_grad()
            loss = criterion(self.classifier(feature_tensor), label_tensor)
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.item()))
        self.is_fitted = True
        return losses

    def predict(self, benchmark: EmbeddingBenchmark) -> NDArray[np.int_]:
        if benchmark.embeddings is None:
            raise ValueError("Benchmark embeddings must be initialized to make predictions")
        if self.n_clusters is None or self.predictions.labels is None:
            raise ValueError("Adapter predictions must be initialized before calling predict")
        # Before enough feedback is available, retain the adapter's original clustering.
        if not self.is_fitted or self.classifier is None:
            return self.predictions.labels

        embeddings = benchmark.embeddings
        n_items = len(embeddings)
        # Initialize a symmetric pairwise matrix; the diagonal represents each item with itself.
        similarities = np.eye(n_items, dtype=np.float64)
        # Process each row in chunks to limit temporary memory usage for large datasets.
        chunk_size = 4096
        self.classifier.eval()
        for first in range(n_items - 1):
            for start in range(first + 1, n_items, chunk_size):
                stop = min(start + chunk_size, n_items)
                second_indices = np.arange(start, stop)
                first_indices = np.full(len(second_indices), first, dtype=np.int_)
                pairs = np.column_stack((first_indices, second_indices))
                features = np.asarray(self._pair_features(embeddings, pairs), dtype=np.float32)
                with torch.no_grad():
                    # Class 1 probability is the learned similarity score for each item pair.
                    probabilities = torch.softmax(self.classifier(torch.as_tensor(features)), dim=1)
                    scores = probabilities[:, 1].cpu().numpy()
                similarities[first, second_indices] = scores
                similarities[second_indices, first] = scores

        # Agglomerative clustering expects distances, so invert the predicted similarities.
        distances = np.clip(1.0 - similarities, 0.0, 1.0)
        pred_labels = AgglomerativeClustering(
            n_clusters=self.n_clusters, metric="precomputed", linkage="average"
        ).fit_predict(distances).astype(np.int_)
        self.predictions.update_labels(pred_labels)
        self.predictions.update_embeddings(benchmark.embeddings)
        return pred_labels

'''
Graph Neural Network Adapter
'''
class GNNAdapter(NNAdapter):
    def __init__(
            self, clusterer: Clusterer, epochs: int, learning_rate: float,
            embeddings: NDArray[np.float64], edge_index: NDArray[np.int64] | torch.Tensor,
            hidden_size: int = 128, scaling_factor: float = 0.2,
            verbose: bool = True,
    ):
        if embeddings is None:
            raise ValueError("Embeddings must be provided to initialize the GNN adapter")

        self.embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        self.edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError(
                f"edge_index must have shape (2, num_edges), got {tuple(self.edge_index.shape)}"
            )
        if self.edge_index.numel() and (
            self.edge_index.min().item() < 0
            or self.edge_index.max().item() >= self.embeddings.shape[0]
        ):
            raise ValueError("edge_index contains node indices outside the embeddings array")
        model = GraphNeuralNet(
            embeddings.shape[1],
            hidden_size=hidden_size,
            scaling_factor=scaling_factor,
        )
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        super().__init__(clusterer, epochs, model, optimizer, verbose)

    '''
    GNN runs one forward pass on the entire graph, then selects the transformed embeddings for each triplet.
    '''
    def learn(self, eval: TripletEval) -> list[float]:
        if not isinstance(eval, TripletEval):
            raise TypeError(
                f"GNNAdapter.learn requires TripletEval, got {type(eval).__name__}"
            )
        if eval.loader is None:
            if eval.dataset is not None and len(eval.dataset) == 0:
                return []
            raise ValueError("TripletEval loader has not been initialized")

        x = eval.dataset.embeddings
        if x is None:
            raise ValueError("TripletEval embeddings have not been initialized")

        edge_index = self.edge_index
        losses = []

        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0
            batch_count = 0

            tqdm_loader = tqdm(
                enumerate(eval.loader),
                total=len(eval.loader),
                desc=f"Epoch {epoch + 1}",
                unit="batch",
                disable=not self.verbose,
            )

            for _, batch in tqdm_loader:
                anchor_ind = batch["anchor_ind"]
                positive_ind = batch["positive_ind"]
                negative_ind = batch["negative_ind"]

                self.optimizer.zero_grad()

                # Transform all nodes using the full graph.
                all_outputs = self.model(x, edge_index)

                # Select transformed vectors for each triplet.
                anchor = all_outputs[anchor_ind]
                positive = all_outputs[positive_ind]
                negative = all_outputs[negative_ind]

                loss = eval.triplet_loss_fn(anchor, positive, negative)

                if eval.preservation_weight > 0:
                    originals = torch.cat([
                        x[anchor_ind],
                        x[positive_ind],
                        x[negative_ind],
                    ])
                    transformed = torch.cat([anchor, positive, negative])

                    preservation_loss = F.mse_loss(
                        transformed,
                        F.normalize(originals, p=2, dim=1),
                    )
                    loss = loss + eval.preservation_weight * preservation_loss

                loss.backward()
                self.optimizer.step()

                loss_value = loss.item()
                total_loss += loss_value
                batch_count += 1
                tqdm_loader.set_postfix(loss=loss_value)

            losses.append(total_loss / batch_count if batch_count else 0.0)

        return losses

    def predict(self, benchmark: EmbeddingBenchmark) -> NDArray[np.int_]:
        if benchmark.embeddings is None:
            raise ValueError("Benchmark embeddings must be initialized to predict")

        if len(benchmark.embeddings) != self.embeddings.shape[0]:
            raise ValueError(
                "Benchmark embeddings must have the same nodes and row order "
                "as the graph used to initialize GNNAdapter"
            )

        original_embeddings = torch.as_tensor(
            benchmark.embeddings,
            dtype=torch.float32,
        )

        self.model.eval()
        with torch.no_grad():
            transformed = self.model(original_embeddings, self.edge_index)

        new_embeddings = transformed.numpy()
        new_pred_labels = self.clusterer.run(new_embeddings)

        self.predictions.update_labels(new_pred_labels)
        self.predictions.update_embeddings(new_embeddings)

        return new_pred_labels
    

class LLMAdapter(EmbeddingAdapter):
    def __init__(
        self, spec: ModelSpec, response_model: type[BaseModel], task: str, n_clusters: Optional[int] = None,
            log_path: Optional[Path] = None, max_usd: Optional[float] = None,
            verbose: bool = True
    ):
        super().__init__(verbose)
        self.spec = spec
        self.response_model = response_model
        self.task = task
        self.client = BedrockClient(self.spec, log_path, max_usd)
        self.n_clusters = n_clusters
        self.IMAGE_PX = 256
        self.HERE = Path(__file__).resolve().parent
        self.cache_dir = self.HERE / "cache"
        self.type_descriptions = {Modality.IMAGE: "an image", Modality.TEXT: "a written description"}
        self.history: list[dict] = []
        self.round_counter = 0

    def setup_predictions(self, benchmark: ModalityBenchmark):
        if benchmark.items is None:
            raise ValueError("Benchmark items must be initialized to setup Adapter predictions")

        reply, record = self.client.ask(
            self.goal_prompt(benchmark.items, benchmark.modality),
            self.system_prompt(benchmark.modality),
            self.response_model,
            self.task,
            lambda r: self.check_reply(r, benchmark.items)
        )
        if reply is None:
            raise RuntimeError("direct clustering failed twice; see llm_calls.jsonl")

        pred_labels = self.extract_labels(reply, benchmark.items)

        print("Start predictions:", pred_labels)
        self.predictions.update_labels(pred_labels)
        self.history.append({"round": self.round_counter, **record})
        self.round_counter += 1

    def learn(self, eval: ClusterEval):
        if eval.loader is None:
            raise ValueError("Data loader has not yet been initialized. Perform eval update first")

        hints_list = []
        for _, batch in enumerate(eval.loader):
            batch_text = eval.render_batch(batch)
            hints_list += batch_text

        self.predictions.update_hints(hints_list)

    def predict(self, benchmark: ModalityBenchmark) -> NDArray[np.int_]:
        reply, record = self.client.ask(
            self.predict_prompt(benchmark.items, benchmark.modality),
            self.system_prompt(benchmark.modality),
            self.response_model,
            self.task,
            lambda r: self.check_reply(r, benchmark.items)
        )
        if reply is None:
            raise RuntimeError("direct clustering failed twice; see llm_calls.jsonl")

        new_pred_labels = self.extract_labels(reply, benchmark.items)

        self.predictions.update_labels(new_pred_labels)
        self.history.append({"round": self.round_counter, **record})
        return new_pred_labels

    def system_prompt(self, modality: Modality) -> str:
        return (
            "You are helping organize a collection of items into groups. Each item is identified only by an "
            f"anonymous id (like item_042) and is shown to you as {self.type_descriptions[modality]}. Use only what is shown. "
            "Always answer with exactly one JSON object and nothing else."
        )

    def goal_prompt(self, items: list[Item], modality: Modality) -> list[Text | Image]:
        pass;

    def predict_prompt(
            self, items: list[Item], modality: Modality
    ) -> list[Text | Image]:
        pass;

    def rules_prompt(self) -> str:
        pass;

    def check_reply(self, reply: BaseModel, items: list[Item]) -> str | None:
        """What is wrong with a clustering (None = valid): exactly k non-empty groups (k = None: at least 2),
        every id exactly once."""
        pass;

    def extract_labels(self, reply: BaseModel, items: list[Item]) -> NDArray[np.int_]:
        pass;

    def item_parts(self, item: Item, modality: Modality, extra: str = "") -> list[Text | Image]:
        """One item as prompt parts: its anonymous id, then its image and/or description, then `extra`."""
        parts: list[Text | Image] = [Text(f"\n--- {item.anon_id} ---\n")]
        if modality == Modality.IMAGE:
            parts.append(Image(self.load_png(item.image_path), label=item.anon_id))
        elif modality == Modality.TEXT:
            parts.append(Text(f"Description: {item.text}"))
        else:
            raise TypeError("Modality should be IMAGE or TEXT")

        parts.append(Text(f"\n{extra}\n"))

        return parts

    def load_png(self, path: Path) -> bytes:
        """The image at `path` shrunk so its longest side is `px` pixels, as PNG bytes. Cached on disk
        under cache_dir/img_<px>/, so each size is only computed once."""
        cached = self.cache_dir / f"img_{self.IMAGE_PX}" / (path.stem + ".png")
        if cached.exists():
            return cached.read_bytes()

        with PILImage.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((self.IMAGE_PX, self.IMAGE_PX), PILImage.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(buf.getvalue())
        return buf.getvalue()

class DirectLLMAdapter(LLMAdapter):
    def __init__(
        self, spec: ModelSpec, n_clusters: Optional[int] = None,
            log_path: Optional[Path] = None, max_usd: Optional[float] = None,
            verbose: bool = True
    ):
        response_model = Grouping
        task = "direct_design"
        super().__init__(spec, response_model, task, n_clusters, log_path, max_usd, verbose)

    def goal_prompt(self, items: list[Item], modality: Modality) -> list[Text | Image]:
        parts = [Text(
            "A user has an ideal way of clustering this collection in mind, which they have not told you. Your job is to "
            "cluster the items so that your clustering matches the one the user wants. After each clustering, the user "
            "gives hints about which items should be closer together and which should be further apart. Generalize "
            "these hints to identify the hidden pattern the user is clustering by, and zero in on it: the clustering has "
            "to be right for every item in the collection, including the many items the hints never mention. How you do "
            "this is up to you.\n\n"
            f"{self.rules_prompt()}\nBelow are all {len(items)} items. "
            "There are no hints yet: they start after your first clustering. "
            "Reply with only the clustering JSON.\n\n"
            "The items:"
        )]

        for item in items:
            parts += self.item_parts(item, modality)

        return parts

    def predict_prompt(
            self, items: list[Item], modality: Modality
    ) -> list[Text | Image]:
        if self.predictions.hints is None:
            raise ValueError("Prediction hints must be initialized to call adapter predict_prompt")

        # only each round's reply: the full record holds the previous prompt, so the prompt would double every round
        history_text = "\n".join(f"round {past['round']}: {past.get('response', '')}" for past in self.history)
        hints_text = "\n".join(self.predictions.hints)
        parts = [Text(
            "A user has an ideal way of clustering this collection in mind, which they have not told you. Your job is to "
            "cluster the items so that your clustering matches the one the user wants. After each clustering, the user "
            "gives hints about which items should be closer together and which should be further apart. Generalize "
            "these hints to identify the hidden pattern the user is clustering by, and zero in on it: the clustering has "
            "to be right for every item in the collection, including the many items the hints never mention. How you do "
            "this is up to you.\n\n"
            f"{self.rules_prompt()}\nBelow are all {len(items)} items. "
            f"What you did in earlier rounds:\n{history_text}\n\n"
            f"Hints from earlier rounds:\n{hints_text}\n\n"
            "Reply with only the clustering JSON.\n\n"
            "The items:"
        )]

        for item in items:
            parts += self.item_parts(item, modality)

        return parts

    def rules_prompt(self) -> str:
        if self.n_clusters is None:
            how_many, count = "exactly one group; use as many groups as you judge best (at least 2)", "at least 2 groups"
        else:
            how_many, count = f"exactly one of exactly {self.n_clusters} groups", f"exactly {self.n_clusters} groups"
        return (
            f"Rules: put every item into {how_many}. A hint \"A should be closer to B than "
            "to C\" is satisfied when A and B are in the same group and C is in a different group. "
             "Similarly, a hint \"D should be closer to E\" is satisfied when D and E are in the same group, and "
             "\"F should be further away from G\" is satisfied when F and G are in different groups.\n\n"
            "A clustering is written as JSON:\n"
            '{"approach": "<in plain words: how you are clustering and why>", '
            '"groups": {"<group name>": ["item_xxx", ...], ...}, '
            '"notes": "<anything you want to remember for later rounds>"}\n'
            f"with {count} and every item id exactly once.\n"
            f"You should only be producing a single json response. However, if you do re-do your clustering, "
            f"then always produce these characters right before the json: \"|||||\n\". If you don't follow"
            f"this response structure, your response will not be accepted."
        )

    def extract_labels(self, reply: Grouping, items: list[Item]) -> NDArray[np.int_]:
        pred_labels = np.full(len(items), -1, dtype=np.int32)
        anon_id_map = {item.anon_id: ind for ind, item in enumerate(items)}
        for gind, group in enumerate(reply.groups.values()):
            id_list = [anon_id_map[aid] for aid in group]
            pred_labels[id_list] = gind

        if np.any(pred_labels == -1):
            raise RuntimeError("Some items have not been labeled yet")

        return pred_labels

    def check_reply(self, reply: Grouping, items: list[Item]) -> str | None:
        """What is wrong with a clustering (None = valid): exactly k non-empty groups (k = None: at least 2),
        every id exactly once."""
        all_ids = [it.anon_id for it in items]
        listed = [a for ids in reply.groups.values() for a in ids]
        problems = []
        n_groups = sum(1 for ids in reply.groups.values() if ids)
        if self.n_clusters is None and n_groups < 2:
            problems.append("there must be at least 2 non-empty groups")
        elif self.n_clusters is not None and n_groups != self.n_clusters:
            problems.append(f"there must be exactly {self.n_clusters} non-empty groups")
        if sorted(listed) != sorted(all_ids):
            dup = sorted({a for a in listed if listed.count(a) > 1})
            unknown = sorted(set(listed) - set(all_ids))
            missing = sorted(set(all_ids) - set(listed))
            problems.append(f"every item exactly once: duplicated {dup[:20]}, unknown {unknown[:20]}, "
                            f"missing {missing[:20]}")
        return "; ".join(problems) or None
