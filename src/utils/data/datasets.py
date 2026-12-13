import torch
from torch.utils.data import Dataset
import numpy as np
from numpy.typing import NDArray
from typing import Optional
from src.utils.data.benchmarks import Benchmark
from src.utils.models.llm import Item


# pytorch's built in dataset class, this allows us to train in batches and seperate the torch tensors
# part of PyTorch's standard protocol
class ContrastiveDataset(Dataset):
    def __init__(self, benchmark: Benchmark, normalize_embeddings: bool):
        self.embeddings: Optional[torch.Tensor] = None
        self.items = benchmark.items
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if benchmark.embeddings is not None:
            self.embeddings = torch.as_tensor(benchmark.embeddings, dtype=torch.float32, device=self.device)
            if normalize_embeddings:
                self.embeddings = self.normalize(self.embeddings)
        self.pairs: list[tuple[int, int, bool]] = []
        self.unconstrained: Optional[torch.Tensor] = None
        self.pred_labels: Optional[torch.Tensor] = None

    def __len__(self):
        return len(self.pairs)
    
    @staticmethod
    def normalize(tensor: torch.Tensor) -> torch.Tensor:
        return (
            tensor / torch.linalg.norm(tensor, dim=1, keepdim=True).clamp_min(1e-12)
        )
    
    def append_data(self, pair: tuple[int, int, bool]):
        self.pairs.append(pair)
    
    def update_stuff(self, unconstrained: Optional[NDArray[np.float64]], pred_labels: NDArray[np.int_]):
        if unconstrained is not None:
            self.unconstrained = torch.tensor(unconstrained, device=self.device)
        self.pred_labels = torch.tensor(pred_labels, device=self.device)

    def __getitem__(self, idx) -> dict[str, torch.Tensor]:
        ind1, ind2, closer = self.pairs[idx]
        ind1_tensor = torch.tensor(ind1, device=self.device)
        ind2_tensor = torch.tensor(ind2, device=self.device)
        closer_tensor = torch.tensor(closer, device=self.device)
        
        return {'ind1': ind1_tensor, 'ind2':  ind2_tensor, 'closer': closer_tensor}

# Store embeddings once and represent each triplet by three row indices
class TripletDataset(Dataset):
    def __init__(self, benchmark: Benchmark, normalize_embeddings: bool):
        self.embeddings: Optional[torch.Tensor] = None
        self.items = benchmark.items
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if benchmark.embeddings is not None:
            self.embeddings = torch.as_tensor(benchmark.embeddings, dtype=torch.float32, device=self.device)
            if normalize_embeddings:
                self.embeddings = self.normalize(self.embeddings)

        self.triplets: list[tuple[int, int, int]] = []

    def __len__(self):
        return len(self.triplets)
    
    @staticmethod
    def normalize(tensor: torch.Tensor) -> torch.Tensor:
        return (
            tensor / torch.linalg.norm(tensor, dim=1, keepdim=True).clamp_min(1e-12)
        )

    def append_data(self, triplets: list[tuple[int, int, int]]):
        # Add this round's feedback to the triplets collected so far
        self.triplets += triplets

    def __getitem__(self, idx) -> dict[str, torch.Tensor]:
        # Look up the three embedding vectors for the triplet at index idx
        a, p, n = self.triplets[idx]
        a_tensor = torch.tensor(a, device=self.device)
        p_tensor = torch.tensor(p, device=self.device)
        n_tensor = torch.tensor(n, device=self.device)

        return {'anchor_ind': a_tensor, 'positive_ind': p_tensor, 'negative_ind': n_tensor}
