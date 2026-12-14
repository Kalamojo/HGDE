import numpy as np
from numpy.typing import NDArray
from sklearn.base import ClusterMixin
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from typing import Optional


class Clusterer:
    """Base Class for clustering embedding data
    
    Performs unsupervised clustering of lists of data embeddings, returning the labels of resulting clusters.

    Consumers:

    `NNAdapter:EmbeddingAdapter` -> called on initial embeddings to provide first predicted labels in `setup_predictions`
                                 -> used to produce prediction labels given adapted embeddings in `predict`
    """
    def __init__(self, method: ClusterMixin):
        self.method = method

    def run(self, embeddings: NDArray[np.float64]) -> NDArray[np.int_]:
        labels = self.method.fit_predict(embeddings)
        return np.array(labels)

class HDBSCANClusterer(Clusterer):
    def __init__(self, min_clusters_size: int = 2):
        method = HDBSCAN(min_cluster_size=min_clusters_size)
        super().__init__(method)

class KMeansClusterer(Clusterer):
    def __init__(self, n_clusters: int, random_state: Optional[int] = None):
        method = KMeans(n_clusters=n_clusters, random_state=random_state)
        super().__init__(method)

class SpectralClusterer(Clusterer):
    def __init__(self, n_clusters: int, random_state: Optional[int] = None, assign_labels: str = 'discretize'):
        method = SpectralClustering(n_clusters=n_clusters, random_state=random_state, assign_labels=assign_labels)
        super().__init__(method)
