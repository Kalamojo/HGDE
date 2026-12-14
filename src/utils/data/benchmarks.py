import numpy as np
from numpy.typing import NDArray
import lancedb
import polars as pl
from pathlib import Path
import re
from collections import defaultdict
from typing import Optional
from collections.abc import Callable
from src.utils.modality import Modality
from src.utils.models.llm import Item


class Benchmark:
    """Base class for sourcing data for Human Guided Dynamic Embeddings (HGDE) Benchmarks
    
    Loads pre-prepared LanceDB vector databases. Takes options for the path of a database, the label and vector columns to be used, and specific categories to be filtered.

    Consumers:

    `ClusterEval`      -> passed to `setup_data` to provide initial data for datasets
                       -> passed to `update` to provide the true labels necessary for sampling embedding reclustering suggestions
    `EmbeddingAdapter` -> passed to `setup_predictions` to provide initial embeddings/items for primary predictions
    `ClusterState`     -> routed to the `ClusterEval` and `EmbeddingAdapter` classes for setup
                       -> used for various metrics logging
    """
    def __init__(
        self, db_path: Path, table_name: str, label_col: str,
        categories: Optional[list[str]] = None
    ):
        self.db_path = db_path
        self.table_name = table_name
        self.label_col = label_col
        self.id_col = "index"
        self.categories = categories
        self.test_mask: Optional[NDArray[np.bool]] = None
        self.test_items: Optional[set[int]] = None
        self.embeddings: Optional[NDArray[np.float64]] = None
        self.items: Optional[list[Item]] = None
        self.load_data()

    def load_df(self, required_columns: set[str]) -> pl.DataFrame:
        if not self.db_path.exists():
            raise ValueError(f"LanceDB database not found at {self.db_path}")

        db = lancedb.connect(str(self.db_path))
        table_names = db.table_names()
        if self.table_name not in table_names:
            raise ValueError(
                f"LanceDB database at {self.db_path} "
                f"does not contain table {self.table_name}"
            )

        table = db.open_table(self.table_name)
        df = table.search().to_polars().with_row_index()

        missing = required_columns - set(df.columns)
        if missing:
            raise ValueError(
                f"Missing {self.table_name} columns: {list(missing)}. "
                f"Available: {list(df.columns)}"
            )

        return df

    def load_members(self, labels: NDArray[np.object_], ids: NDArray[np.uint32], unique_labels: NDArray[np.object_]):
        self.true_labels = labels
        self.ids = ids
        self.unique_labels = unique_labels

    def load_data(self):
        pass;

class TestBenchmark(Benchmark):
    def __init__(self, db_path: Path, table_name: str, label_col: str,
                 test_fraction: float = 0.0, categories: Optional[list[str]] = None,
                 seed: Optional[int] = None):
        self.test_fraction = test_fraction
        self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        super().__init__(db_path, table_name, label_col, categories)

    def set_test_items(self):
        """Hold out a fixed random fraction of items: they never appear in any sampled pair or
        triplet, so metrics on them measure generalization. 0.0 = no held-out items."""
        n = len(self.true_labels)
        self.test_mask = np.zeros(n, dtype=bool)
        n_test = int(round(self.test_fraction * n))
        if n_test:
            # its own rng, so every benchmark class picks the same test items for the same seed
            self.test_mask[np.random.default_rng(self.seed).choice(n, n_test, replace=False)] = True
        self.test_items = set(np.flatnonzero(self.test_mask).tolist())

    def load_members(self, labels: NDArray[np.object_], ids: NDArray[np.uint32], unique_labels: NDArray[np.object_]):
        super().load_members(labels, ids, unique_labels)
        self.set_test_items()

    def build_clusters(
        self, labels: NDArray[np.object_ | np.int_]
    ) -> dict[np.object_ | np.int_, set[int]]:
        clusters = defaultdict(set)

        for i in range(len(labels)):
            if i in self.test_items:
                continue;
            clusters[labels[i]].add(i)

        return clusters

class EmbeddingBenchmark(TestBenchmark):
    def __init__(self, db_path: Path, table_name: str, vector_col: str, label_col: str,
                 test_fraction: float = 0.0, categories: Optional[list[str]] = None, seed: int = 0):
        self.vector_col = vector_col
        super().__init__(db_path, table_name, label_col, test_fraction, categories,  seed)

    def load_data(self):
        required_columns = {self.vector_col, self.label_col, self.id_col}
        df = self.load_df(required_columns)

        embeddings = df[self.vector_col].to_numpy()
        labels = df[self.label_col].to_numpy()
        ids = df[self.id_col].to_numpy()

        if self.categories is not None:
            idx = []
            for i in range(len(labels)):
                if labels[i] in self.categories:
                    idx.append(i)
            embeddings = embeddings[idx]
            labels = labels[idx]
            ids = ids[idx]

        unique_labels = np.unique(labels)
        self.embeddings = embeddings
        self.load_members(labels, ids, unique_labels)

class MixedEmbeddingBenchmark(TestBenchmark):
    def __init__(
        self, db_path: Path, table_name: str, vector_columns: list[str],
        label_col: str, test_fraction: float = 0.0,
        categories: Optional[list[str]] = None, seed: Optional[int] = None
    ):
        self.vector_col = vector_columns
        super().__init__(db_path, table_name, label_col, test_fraction, categories,  seed)

    def load_data(self):
        required_columns = set(self.vector_col) | {self.label_col, self.id_col}
        df = self.load_df(required_columns)

        column_embeddings = []
        for column in self.vector_col:
            values = np.asarray(df[column].to_list())
            if values.ndim == 1:
                values = values.reshape(-1, 1)
            column_embeddings.append(values)

        selected_columns = self.rng.integers(0, len(column_embeddings), size=len(df))
        embeddings = np.asarray([
            column_embeddings[column_index][row_index]
            for row_index, column_index in enumerate(selected_columns)
        ], dtype=np.float32)
        labels = df[self.label_col].to_numpy()
        ids = df[self.id_col].to_numpy()

        if self.categories is not None:
            idx = []
            for i in range(len(labels)):
                if labels[i] in self.categories:
                    idx.append(i)
            embeddings = embeddings[idx]
            labels = labels[idx]
            ids = ids[idx]

        unique_labels = np.unique(labels)

        self.embeddings = embeddings
        self.load_members(labels, ids, unique_labels)

class ModalityBenchmark(TestBenchmark):
    def __init__(
        self, db_path: Path, table_name: str, data_col: str, modality: Modality, 
        label_col: str, test_fraction: float = 0.0, 
        categories: Optional[list[str]] = None, seed: Optional[int] = None
    ):
        self.data_col = data_col
        self.modality = modality
        super().__init__(db_path, table_name, label_col, test_fraction, categories, seed)

    def load_items(self, df: pl.DataFrame, idx: list[int]):
        pass;

    def load_data(self):
        required_columns = {self.data_col, self.label_col, self.id_col}
        df = self.load_df(required_columns)

        labels = df[self.label_col].to_numpy()
        ids = df[self.id_col].to_numpy()

        if self.categories is not None:
            idx = []
            for i in range(len(labels)):
                if labels[i] in self.categories:
                    idx.append(i)
            labels = labels[idx]
            ids = ids[idx]
        else:
            idx = list(range(len(labels)))

        unique_labels = np.unique(labels)
        self.load_items(df, idx)
        self.load_members(labels, ids, unique_labels)

class PokemonBenchmark(EmbeddingBenchmark):
    def __init__(
        self, db_path: Path, vector_col: str, label_col: str, 
        test_fraction: float = 0.0, categories: list[str] = None, 
        seed: Optional[int] = None
    ):
        table_name = "pokemon"
        super().__init__(db_path, table_name, vector_col, label_col, test_fraction, categories,  seed)

class PokemonMixedBenchmark(MixedEmbeddingBenchmark):
    def __init__(
        self, db_path: Path, vector_columns: list[str], label_col: str, 
        test_fraction: float = 0.0, categories: list[str] = None, 
        seed: Optional[int] = None
    ):
        table_name = "pokemon"
        super().__init__(db_path, table_name, vector_columns, label_col, test_fraction, categories,  seed)

class PokemonModalityBenchmark(ModalityBenchmark):
    def __init__(
        self, db_path: Path, data_col: str, modality: Modality, label_col: str,
        test_fraction: float = 0.0, categories: Optional[list[str]] = None,
        seed: Optional[int] = None
    ):
        table_name = "pokemon"
        self.name_col = "name"
        self.REPO_ROOT = Path(__file__).resolve().parents[3]
        super().__init__(db_path, table_name, data_col, modality, label_col, test_fraction, categories,  seed)

    @staticmethod
    def make_redactor(names: NDArray[np.object_]) -> Callable[[str, str], str]:
        """Return redact(text, own_name). It replaces the item's own name with "this Pokémon" and every
        other Pokémon name with "another Pokémon", so the text gives away neither the item's identity nor
        its evolution family. Names shorter than 3 characters are skipped (they would match ordinary words)."""
        long_names = [n for n in names if len(n) >= 3]
        # longest names first, so "Mewtwo" is matched before "Mew"; (?<!\w)/(?!\w) = whole words only
        pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in long_names) + r")(?!\w)", flags=re.I)

        def replace(m, own_name):
            word = "this Pokémon" if m.group(0).lower() == own_name.lower() else "another Pokémon"
            before = m.string[:m.start()].rstrip()
            # capitalize at the start of the text or of a sentence
            return word[0].upper() + word[1:] if not before or before[-1] in ".!?" else word

        def redact(text: str, own_name: str) -> str:
            return pattern.sub(lambda m: replace(m, own_name), text)

        return redact

    def load_items(self, df: pl.DataFrame, idx: list[int]):
        raw_data = df[self.data_col].to_numpy()
        names = df[self.name_col].to_numpy()

        redactor = self.make_redactor(names)
        perm = self.rng.permutation(len(idx))
        items = []
        ind = 0
        for i in idx:
            if self.modality == Modality.IMAGE:
                item = Item(idx=i, anon_id=f"item_{perm[ind]:03d}", image_path=self.REPO_ROOT / raw_data[i])
            elif self.modality == Modality.TEXT:
                item = Item(idx=i, anon_id=f"item_{perm[ind]:03d}", text=redactor(raw_data[i], names[i]))
            else:
                raise TypeError("Modality should be IMAGE or TEXT")
            items.append(item)
            ind += 1

        self.items = items

class CelebaBenchmark(EmbeddingBenchmark):
    def __init__(
        self, db_path: Path, vector_col: str, label_col: str, 
        test_fraction: float = 0.0, categories: list[str] = None, 
        seed: Optional[int] = None
    ):
        table_name = "celeba"
        super().__init__(db_path, table_name, vector_col, label_col, test_fraction, categories,  seed)
