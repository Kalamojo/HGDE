import torch
from torch.nn import TripletMarginLoss
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from numpy.typing import NDArray
import itertools
from collections import defaultdict
import random
from typing import Optional
from collections.abc import Callable
from src.utils.data.datasets import ContrastiveDataset, TripletDataset
from src.utils.data.benchmarks import Benchmark
from src.utils.predictions import Predictions


class ClusterEval:
    def __init__(
        self, batch_size, shuffle_data, seed: Optional[int]
    ):
        self.dataset: Optional[Dataset] = None
        self.loader: Optional[DataLoader] = None
        self.batch_size = batch_size
        self.shuffle_data = shuffle_data
        self.seed = seed
        self.rng = random.Random(self.seed)      # all feedback sampling draws from this, so runs are reproducible

    def setup_data(self, benchmark: Benchmark):
        pass;
    
    def setup_loader(self):
        self.loader = DataLoader(self.dataset, self.batch_size, self.shuffle_data)
    
    def update(self, predictions: Predictions, benchmark: Benchmark):
        if self.dataset is None:
            self.setup_data(benchmark)

    def loss(
            self, batch: dict[str, torch.Tensor],
            embed_call: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        pass;

    def render_batch(self, batch: dict[str, torch.Tensor]) -> list[str]:
        pass;

    def fetch_must_links(
        self, pred_labels: NDArray[np.int_], true_labels: NDArray[np.int_]
    ) -> list[tuple[int, int]]:
        true_clusters = self.build_clusters(true_labels)
        must_link = []

        for cluster in true_clusters.values():
            seen = set()
            for ind1 in cluster:
                seen.add(ind1)
                for ind2 in cluster.difference(seen):
                    if pred_labels[ind1] != pred_labels[ind2]:
                        must_link.append((ind1, ind2))

        return must_link

    def fetch_must_not_links(
        self, pred_labels: NDArray[np.int_], true_labels: NDArray[np.int_]
    ) -> list[tuple[int, int]]:
        pred_clusters = self.build_clusters(pred_labels)
        must_not_link = []

        for cluster in pred_clusters.values():
            seen = set()
            for ind1 in cluster:
                seen.add(ind1)
                for ind2 in cluster.difference(seen):
                    if true_labels[ind1] != true_labels[ind2]:
                        must_not_link.append((ind1, ind2))

        return must_not_link

    @staticmethod
    def build_clusters(labels: NDArray[np.object_ | np.int_]) -> dict[np.object_ | np.int_, set[int]]:
        clusters = defaultdict(set)

        for i in range(len(labels)):
            clusters[labels[i]].add(i)

        return clusters

# JohnEval

class ContrastiveEval(ClusterEval):
    def __init__(
        self, batch_size: int = 16, shuffle_data: bool = True,
        normalize_embeddings: bool = True, margin: float = 2.0,
        unconstrained_weight: float = 1.0, seed: Optional[int] = None
    ):
        super().__init__(batch_size, shuffle_data, seed)
        self.normalize_embeddings = normalize_embeddings
        self.margin = margin
        self.unconstrained_weight = unconstrained_weight

    def setup_data(self, benchmark: Benchmark):
        self.dataset: ContrastiveDataset = ContrastiveDataset(benchmark, self.normalize_embeddings)
    
    def update(self, predictions: Predictions, benchmark: Benchmark):
        super().update(predictions, benchmark)
        if predictions.labels is None:
            raise ValueError("Prediction labels must be initialized to call eval update")
        
        sampled_move = self.sample_pair(predictions.labels, benchmark.true_labels)
        if sampled_move is not None:            # None = nothing left to fix
            self.dataset.append_data(sampled_move)
        self.dataset.update_stuff(predictions.embeddings, predictions.labels)
        
        if self.loader is None:
            self.setup_loader()
    
    def sample_pair(
        self, pred_labels: NDArray[np.int_], true_labels: NDArray[np.int_]
    ) -> tuple[int, int, bool] | None:
        """One (i, j, must_link) correction, or None when the clustering has nothing left to fix."""
        must_links = self.fetch_must_links(pred_labels, true_labels)
        must_not_links = self.fetch_must_not_links(pred_labels, true_labels)

        all_links = must_links + must_not_links
        all_direction_flags = [(True,)] * len(must_links) + [(False,)] * len(must_not_links)
        all_pairs = [link + flag for link, flag in zip(all_links, all_direction_flags)]
        if not all_pairs:
            return None

        pair = self.rng.choice(all_pairs)
        return pair

    def loss(
            self, batch: dict[str, torch.Tensor],
            embed_call: Callable[[torch.Tensor], torch.Tensor],
            goal_oriented: bool = True
    ) -> torch.Tensor:
        if self.dataset.embeddings is None:
            raise ValueError("Dataset embeddings must be initialized to call eval loss")
        if self.dataset.pred_labels is None:
            raise ValueError("Dataset labels must be initialized to call eval loss")

        ind1, ind2, closer = batch["ind1"], batch["ind2"], batch["closer"]
        item1 = self.dataset.embeddings[ind1]
        item2 = self.dataset.embeddings[ind2]
        label1 = self.dataset.pred_labels[ind1]
        label2 = self.dataset.pred_labels[ind2]
        unconstrained = self.dataset.unconstrained
        pred_labels = self.dataset.pred_labels
        item1_out, item2_out = embed_call(item1), embed_call(item2)

        if goal_oriented:
            goal = [bool(l1 == l2) == bool(c) for l1, l2, c in zip(label1, label2, closer)]
        else:
            goal = [False] * item1.shape[0]
        non_goal_indices = [i for i, is_goal in enumerate(goal) if not is_goal]

        m = self.dataset.embeddings.shape[0]
        n = item1.shape[0]
        weight = (m/n)+1
        uncon_weight = (m+n)/(m+(m*n))

        indices = None
        distance = None
        if non_goal_indices:
            indices = torch.tensor(non_goal_indices, device=item1_out.device)
            distance = torch.linalg.vector_norm(
                item1_out.index_select(0, indices) - item2_out.index_select(0, indices), dim=1
            )
        
        unconstrained_loss_mean = 0

        if self.unconstrained_weight > 0:
            unconstrained_loss = []
            for uncon in range(len(unconstrained)):
                for con in range(len(item1)):
                    if goal[con]:
                        continue
                    positive1 = (label1[con] == pred_labels[uncon] and not closer[con]) or (closer[con] and label2[con] == pred_labels[uncon])
                    positive2 = (label2[con] == pred_labels[uncon] and not closer[con]) or (closer[con] and label1[con] == pred_labels[uncon])
                    distance1 = torch.linalg.vector_norm(item1_out[con] - unconstrained[uncon], dim=0)
                    distance2 = torch.linalg.vector_norm(item2_out[con] - unconstrained[uncon], dim=0)
                    if positive1:
                        unconstrained_loss.append(uncon_weight * distance1.square())
                    else:
                        unconstrained_loss.append(uncon_weight * F.relu(self.margin - distance1).square())
                    if positive2:
                        unconstrained_loss.append(uncon_weight * distance2.square())
                    else:
                        unconstrained_loss.append(uncon_weight * F.relu(self.margin - distance2).square())
            if unconstrained_loss:
                unconstrained_loss_mean = torch.stack(unconstrained_loss).mean()
        
        if non_goal_indices:
            non_goal_closer = closer.index_select(0, indices)
            loss = torch.where(
                non_goal_closer,
                weight * distance.square(),
                weight * F.relu(self.margin - distance).square()
            )
        else:
            loss = item1_out.sum() * 0

        final_loss = loss.mean() + self.unconstrained_weight * unconstrained_loss_mean
        '''together = []
        for i in range(len(item1)):
            together.append((item1[i], item2[i], item1_out[i], item2_out[i]))
        got_closer = [(torch.linalg.vector_norm(one_in - two_in, dim=0) > torch.linalg.vector_norm(one_out - two_out, dim=0)).item() for (one_in, two_in, one_out, two_out) in together]
        print(f"\ngoal achieved: {goal}\ngot closer: {got_closer}\n")'''
        return final_loss

    def render_batch(self, batch: dict[str, torch.Tensor]) -> list[str]:
        if self.dataset.items is None:
            raise ValueError("Dataset items must be initialized to call eval render_batch")

        ind1_all, ind2_all, closer_all = batch["ind1"], batch["ind2"], batch["closer"]

        batch_text = []
        for ind1, ind2, closer in zip(ind1_all, ind2_all, closer_all):
            item1 = self.dataset.items[ind1]
            item2 = self.dataset.items[ind2]
            closer_text = "closer to" if closer else "further away from"
            batch_text.append(
                f"{item1.anon_id} should be {closer_text} {item2.anon_id}"
            )

        return batch_text

class ContrastiveProjectionEval(ContrastiveEval):
    def __init__(
            self, batch_size: int = 16, shuffle_data: bool = True,
            margin: float = 2.0, l1_reg: float = 0.0001
        ):
            super().__init__(batch_size, shuffle_data)
            self.margin = margin
            self.l1_reg = l1_reg
    def loss(
                self, batch: dict[str, torch.Tensor], model: nn.Module
        ) -> torch.Tensor:
            item1, item2, label1, label2, closer, total_items, unconstrained, pred_labels, embeddings = batch["item1"], batch["item2"], batch["label1"], batch["label2"], batch["closer"], batch["total_items"], batch["unconstrained"], batch["pred_labels"], batch["embeddings"]
            item1_out, item2_out = model(item1), model(item2)
    
            m = total_items[-1]
            n = item1.shape[0]
            weight = (m/n)+1
            uncon_weight = (m+n)/(m+(m*n))
            distance = torch.linalg.vector_norm(
                item1_out - item2_out, dim=1
            )
            directions = []
            uncon_mean = embeddings[-1].mean()
            for n in range(len(item1)):
                if closer[n]:
                    directions.append((item1[n] + item2[n])/2 - uncon_mean)
                else:
                    directions.append((item1[n] - item2[n])/2 - uncon_mean)
            unconstrained_loss = []
            for uncon in range(len(unconstrained)):
                for con in range(len(item1)):
                    projection = torch.dot(unconstrained[uncon][-1], directions[con])
                    positive1 = projection > 0
                    positive2 = positive1 and closer[con]
                    distance1 = torch.linalg.vector_norm(item1_out[con] - unconstrained[uncon][-1], dim=0)
                    distance2 = torch.linalg.vector_norm(item2_out[con] - unconstrained[uncon][-1], dim=0)
                    if positive1:
                        unconstrained_loss.append(uncon_weight * abs(projection) * distance1.square())
                    else:
                        unconstrained_loss.append(uncon_weight * abs(projection) * F.relu(self.margin - distance1).square())
                    if positive2:
                        unconstrained_loss.append(uncon_weight * abs(projection) * distance2.square())
                    else:
                        unconstrained_loss.append(uncon_weight * abs(projection) * F.relu(self.margin - distance2).square())
            if unconstrained_loss:
                unconstrained_loss_mean = torch.stack(unconstrained_loss).mean()
            else:
                unconstrained_loss_mean = 0
            
            loss = torch.where(
                closer,
                weight * distance.square(),
                weight * F.relu(self.margin - distance).square()
            )
    
            l1_norm = sum(p.abs().sum() for name, p in model.named_parameters() if 'bias' not in name)
            final_loss = loss.mean() + unconstrained_loss_mean + self.l1_reg * l1_norm
            '''together = []
            for i in range(len(item1)):
                together.append((item1[i], item2[i], item1_out[i], item2_out[i]))
            got_closer = [(torch.linalg.vector_norm(one_in - two_in, dim=0) > torch.linalg.vector_norm(one_out - two_out, dim=0)).item() for (one_in, two_in, one_out, two_out) in together]
            print(f"\ngoal achieved: {goal}\ngot closer: {got_closer}\n")'''
            return final_loss
    

# JayEval

class TripletEval(ClusterEval):
    def __init__(
        self, batch_size: int = 16, shuffle_data: bool = True,
        normalize_embeddings: bool = True, margin: float = 2.0,
        preservation_weight: float = 0.05, triplets_per_round: int = 32,
        seed: Optional[int] = None
    ):
        super().__init__(batch_size, shuffle_data, seed)
        self.triplet_loss_fn = TripletMarginLoss(margin=margin, p=2)
        self.normalize_embeddings = normalize_embeddings
        self.preservation_weight = preservation_weight
        self.triplets_per_round = triplets_per_round
    
    def setup_data(self, benchmark: Benchmark):
        self.dataset: TripletDataset = TripletDataset(benchmark, self.normalize_embeddings)
    
    def update(self, predictions: Predictions, benchmark: Benchmark):
        super().update(predictions, benchmark)
        if predictions.labels is None:
            raise ValueError("Prediction labels must be initialized to call eval update")
        
        sampled_moves = self.sample_triplets(predictions.labels, benchmark.true_labels)
        self.dataset.append_data(sampled_moves)
        
        if self.loader is None:
            self.setup_loader()

    def sample_triplets(
        self, pred_labels: NDArray[np.int_], true_labels: NDArray[np.int_]
    ) -> list[tuple[int, int, int]]:
        """Up to `count` (anchor, positive, negative) triplets for one item to move; [] when nothing is left to fix."""
        must_links = self.fetch_must_links(pred_labels, true_labels)
        pred_clusters = self.build_clusters(pred_labels)

        all_moves_dict: dict[tuple[int, np.int_], tuple[int, set[int], set[int]]] = {}
        for item_1, item_2 in must_links:
            from_cluster_label = pred_labels[item_1]
            to_cluster_label = pred_labels[item_2]
            move = (item_1, to_cluster_label)
            if move in all_moves_dict:
                continue;
            
            positives = pred_clusters[to_cluster_label]
            negatives = pred_clusters[from_cluster_label].difference({item_1})
            all_moves_dict[move] = (item_1, positives, negatives)

        all_moves = [
            (item, positives, negatives)
            for item, positives, negatives in all_moves_dict.values()
            if len(negatives) > 0
        ]
        if not all_moves:
            return []
        chosen_item, positives, negatives = self.rng.choice(all_moves)

        triplet_options = list(itertools.product([chosen_item], positives, negatives))
        to_choose = min(len(triplet_options), self.triplets_per_round)
        triplets = self.rng.sample(triplet_options, to_choose)
        return triplets

    def loss(
            self, batch: dict[str, torch.Tensor],
            embed_call: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        if self.dataset.embeddings is None:
            raise ValueError("Dataset embeddings must be initialized to call eval loss")

        anchor_ind, positive_ind, negative_ind = batch["anchor_ind"], batch["positive_ind"], batch["negative_ind"]
        anchor = self.dataset.embeddings[anchor_ind]
        positive = self.dataset.embeddings[positive_ind]
        negative = self.dataset.embeddings[negative_ind]
        a_out, p_out, n_out = embed_call(anchor), embed_call(positive), embed_call(negative)
        
        triplet_loss = self.triplet_loss_fn(a_out, p_out, n_out)
        preservation_loss = 0
        if self.preservation_weight > 0:
            originals = torch.cat((anchor, positive, negative), dim=0)
            transformed = torch.cat((a_out, p_out, n_out), dim=0)
            preservation_loss = F.mse_loss(transformed, F.normalize(originals, p=2, dim=1))
        
        loss = triplet_loss + self.preservation_weight * preservation_loss
        return loss

    def render_batch(self, batch: dict[str, torch.Tensor]) -> list[str]:
        if self.dataset.items is None:
            raise ValueError("Dataset items must be initialized to call eval render_batch")

        anchor_ind_all, positive_ind_all, negative_ind_all = batch["anchor_ind"], batch["positive_ind"], batch["negative_ind"]

        batch_text = []
        for aind, pind, nind in zip(anchor_ind_all, positive_ind_all, negative_ind_all):
            anchor = self.dataset.items[aind]
            positive = self.dataset.items[pind]
            negative = self.dataset.items[nind]
            batch_text.append(
                f"{anchor.anon_id} should be closer to {positive.anon_id} than to {negative.anon_id}"
            )

        return batch_text
