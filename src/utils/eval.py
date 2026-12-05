import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import Any, Optional
from src.utils.data.datasets import ContrastiveDataset, TripletDataset
from src.utils.data.benchmarks import Benchmark
from src.utils.predictions import Predictions


class ClusterEval:
    def __init__(
        self, batch_size: int = 16, shuffle_data: bool = True
    ):
        self.dataset: Optional[Dataset] = None
        self.loader: Optional[DataLoader] = None
        self.batch_size = batch_size
        self.shuffle_data = shuffle_data

    def setup_data(self, benchmark: Benchmark):
        pass;
    
    def setup_loader(self):
        self.loader = DataLoader(self.dataset, self.batch_size, self.shuffle_data)
    
    def update(self, predictions: Predictions, benchmark: Benchmark):
        if self.dataset is None:
            self.setup_data(benchmark)

    def loss(self, batch: Any, model: nn.Module) -> torch.Tensor:
        pass;

# JohnEval

class ContrastiveEval(ClusterEval):
    def __init__(
        self, batch_size: int = 16, shuffle_data: bool = True,
        margin: float = 2.0, l1_reg: float = 0.0001
    ):
        super().__init__(batch_size, shuffle_data)
        self.margin = margin
        self.l1_reg = l1_reg

    def setup_data(self, benchmark: Benchmark):
        self.dataset: ContrastiveDataset = ContrastiveDataset(benchmark.embeddings)
    
    def update(self, predictions: Predictions, benchmark: Benchmark):
        super().update(predictions, benchmark)
        if predictions.labels is None or predictions.embeddings is None:
            raise ValueError("Prediction labels and embeddings must be initialized to call eval update")
        
        sampled_move = benchmark.sample_pair(predictions.labels)
        if sampled_move is not None:            # None = nothing left to fix
            self.dataset.append_data(sampled_move)
        self.dataset.update_stuff(predictions.embeddings, predictions.labels)
        
        if self.loader is None:
            self.setup_loader()

    def loss(
            self, batch: dict[str, torch.Tensor], model: nn.Module
    ) -> torch.Tensor:
        goal_oriented = True
        item1, item2, label1, label2, closer, total_items, unconstrained, pred_labels = batch["item1"], batch["item2"], batch["label1"], batch["label2"], batch["closer"], batch["total_items"], batch["unconstrained"], batch["pred_labels"]
        item1_out, item2_out = model(item1), model(item2)

        if goal_oriented:
            goal = [bool(l1 == l2) == bool(c) for l1, l2, c in zip(label1, label2, closer)]
        else:
            goal = [False] * item1.shape[0]
        non_goal_indices = [i for i, is_goal in enumerate(goal) if not is_goal]

        m = total_items[-1]
        n = item1.shape[0]
        weight = (m/n)+1
        uncon_weight = (m+n)/(m+(m*n))
        
        if non_goal_indices:
            indices = torch.tensor(non_goal_indices, device=item1_out.device)
            distance = torch.linalg.vector_norm(
                item1_out.index_select(0, indices) - item2_out.index_select(0, indices), dim=1
            )
        unconstrained_loss = []
        for uncon in range(len(unconstrained)):
            for con in range(len(item1)):
                if goal[con]:
                    continue
                positive1 = (label1[con] == pred_labels[uncon][-1] and not closer[con]) or (closer[con] and label2[con] == pred_labels[uncon][-1])
                positive2 = (label2[con] == pred_labels[uncon][-1] and not closer[con]) or (closer[con] and label1[con] == pred_labels[uncon][-1])
                distance1 = torch.linalg.vector_norm(item1_out[con] - unconstrained[uncon][-1], dim=0)
                distance2 = torch.linalg.vector_norm(item2_out[con] - unconstrained[uncon][-1], dim=0)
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
        else:
            unconstrained_loss_mean = 0
        
        if non_goal_indices:
            non_goal_closer = closer.index_select(0, indices)
            loss = torch.where(
                non_goal_closer,
                weight * distance.square(),
                weight * F.relu(self.margin - distance).square()
            )
        else:
            loss = item1_out.sum() * 0

        l1_norm = sum(p.abs().sum() for name, p in model.named_parameters() if 'bias' not in name)
        final_loss = loss.mean() + unconstrained_loss_mean + self.l1_reg * l1_norm
        '''together = []
        for i in range(len(item1)):
            together.append((item1[i], item2[i], item1_out[i], item2_out[i]))
        got_closer = [(torch.linalg.vector_norm(one_in - two_in, dim=0) > torch.linalg.vector_norm(one_out - two_out, dim=0)).item() for (one_in, two_in, one_out, two_out) in together]
        print(f"\ngoal achieved: {goal}\ngot closer: {got_closer}\n")'''
        return final_loss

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
        margin: float = 0.2, preservation_weight: float = 0.05, 
        triplets_per_round: int = 16,
    ):
        super().__init__(batch_size, shuffle_data)
        self.triplet_loss_fn = nn.TripletMarginLoss(margin=margin, p=2)
        self.preservation_weight = preservation_weight
        self.triplets_per_round = triplets_per_round
    
    def setup_data(self, benchmark: Benchmark):
        self.dataset: TripletDataset = TripletDataset(benchmark.embeddings)
    
    def update(self, predictions: Predictions, benchmark: Benchmark):
        super().update(predictions, benchmark)
        if predictions.labels is None:
            raise ValueError("Prediction labels and embeddings must be initialized to call eval update")
        
        sampled_moves = benchmark.sample_triplets(predictions.labels, count=self.triplets_per_round)
        self.dataset.append_data(sampled_moves)
        
        if self.loader is None:
            self.setup_loader()

    def loss(
            self, batch: dict[str, torch.Tensor], model: nn.Module
    ) -> torch.Tensor:
        anchor, positive, negative = batch["anchor"], batch["positive"], batch["negative"]
        a_out, p_out, n_out = model(anchor), model(positive), model(negative)
        
        triplet_loss = self.triplet_loss_fn(a_out, p_out, n_out)
        originals = torch.cat((anchor, positive, negative), dim=0)
        transformed = torch.cat((a_out, p_out, n_out), dim=0)
        preservation_loss = F.mse_loss(transformed, F.normalize(originals, p=2, dim=1))
        
        loss = triplet_loss + self.preservation_weight * preservation_loss
        return loss
