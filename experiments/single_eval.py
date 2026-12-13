from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.utils.state import ClusterState
from src.utils.data.benchmarks import PokemonBenchmark, PokemonMixedBenchmark, PokemonModalityBenchmark
from src.utils.clusterings import HDBSCANClusterer, KMeansClusterer, SpectralClusterer
from src.utils.eval import ContrastiveEval, TripletEval
from src.utils.adapters import JohnAdapter, JayAdapter, DirectLLMAdapter, SAEAdapter
from src.utils.models.llm import ModelSpec
from src.utils.modality import Modality


if __name__ == "__main__":
    vector_col = "image_vector"
    #vector_columns = ["image_vector", "text_vector"]
    #data_col = "text"
    #modality = Modality.TEXT
    label_col = "color"
    categories = ["red", "blue"]
    normalize_embeddings = True
    batch_size = 16
    test_fraction = 0.2
    seed = 42
    epochs = 20
    learning_rate = 0.00005
    penalty_weight = 0
    #penalty_weight = 0.05
    #spec = ModelSpec("sonnet", "global.anthropic.claude-sonnet-4-6", True, "us-east-2", 2.0, 10.0)
    #spec = ModelSpec("opus", "global.anthropic.claude-opus-4-6-v1", True, "us-east-2", 4.0, 20.0)
    #log_path = repo_root / "experiments" / "llm_results" / "llm_calls.jsonl"

    rounds = 20

    benchmark = PokemonBenchmark(repo_root / "data" / "pokemon_db", vector_col, label_col, categories=categories, test_fraction=test_fraction, seed=seed)
    #benchmark = PokemonMixedBenchmark(repo_root / "data" / "pokemon_db", vector_columns, label_col, categories=categories, test_fraction=test_fraction, seed=seed)
    #benchmark = PokemonModalityBenchmark(repo_root / "data" / "pokemon_db", data_col, modality, label_col, categories=categories, test_fraction=test_fraction, seed=seed)
    clusterer = KMeansClusterer(benchmark.unique_labels.shape[0])
    #clusterer = SpectralClusterer(benchmark.unique_labels.shape[0], assign_labels='discretize')
    #clusterer = HDBSCANClusterer()
    #adapter = JohnAdapter(clusterer, epochs, learning_rate, benchmark.embeddings)
    #adapter = JayAdapter(clusterer, epochs, learning_rate, benchmark.embeddings)
    #adapter = DirectLLMAdapter(spec, benchmark.unique_labels.shape[0], log_path=log_path)
    adapter = SAEAdapter(clusterer, epochs, learning_rate, benchmark.embeddings)
    #eval = ContrastiveEval(batch_size, seed=seed, normalize_embeddings=normalize_embeddings, unconstrained_weight=penalty_weight)
    eval = TripletEval(batch_size, seed=seed, normalize_embeddings=normalize_embeddings, preservation_weight=penalty_weight)
    
    
    cluster_state = ClusterState(benchmark, eval, adapter)
    cluster_state.full_recluster(rounds)
