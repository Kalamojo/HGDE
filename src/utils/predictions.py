import numpy as np
from numpy.typing import NDArray
from typing import Optional


class Predictions:
    """Class for Human Guided Dynamic Embedding (HGDE) Adapter predictions
    
    Stores the labels, embeddings, and/or hints produced by the an embedding adaptation method

    Consumers:

    `EmbeddingAdapter` -> initialized by the class
                       -> called when predictions are initially set up by `setup_predictions`
                       -> called after final predictions are made with `predict`
    `ClusterEval`      -> passed to `update` to provide the predicted labels necessary for sampling embedding reclustering suggestions
    """
    def __init__(self):
        self.labels: Optional[NDArray[np.int_]] = None
        self.embeddings: Optional[NDArray[np.float64]] = None
        self.hints: Optional[list[str]] = None
    
    def update_labels(self, labels: NDArray[np.int_]):
        self.labels = labels
    
    def update_embeddings(self, embeddings: NDArray[np.float64]):
        self.embeddings = embeddings

    def update_hints(self, hints: list[str]):
        self.hints = hints
