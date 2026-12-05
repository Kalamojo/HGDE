from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.utils.state import ClusterState
from src.utils.data.benchmarks import PokemonBenchmark, PokemonModalityBenchmark
from src.utils.clusterings import HDBSCANClusterer, KMeansClusterer
from src.utils.eval import ContrastiveEval, TripletEval
from src.utils.adapters import JohnAdapter, JayAdapter, DirectLLMAdapter
from src.utils.models.llm import ModelSpec
from src.utils.modality import Modality


if __name__ == "__main__":
    #vector_col = "image_vector"
    data_col = "image_path"
    modality = Modality.IMAGE
    label_col = "color"
    categories = ["red", "blue"]
    batch_size = 16
    #epochs = 20
    #learning_rate = 0.001
    #spec = ModelSpec("sonnet", "global.anthropic.claude-sonnet-4-6", True, "us-east-2", 2.0, 10.0)
    spec = ModelSpec("opus", "global.anthropic.claude-opus-4-6-v1", True, "us-east-2", 4.0, 20.0)
    log_path = repo_root / "experiments" / "llm_calls.jsonl"

    rounds = 10

    #benchmark = PokemonBenchmark(repo_root / "data" / "pokemon_db", vector_col, label_col, categories=categories, test_fraction=0.2, seed=42)
    benchmark = PokemonModalityBenchmark(repo_root / "data" / "pokemon_db", data_col, modality, label_col, categories=categories, test_fraction=0.2, seed=42)
    #clusterer = KMeansClusterer(benchmark.unique_labels.shape[0])
    #adapter = JohnAdapter(clusterer, epochs, learning_rate, benchmark.embeddings.shape[1])
    #adapter = JayAdapter(clusterer, epochs, learning_rate, benchmark.embeddings.shape[1])
    adapter = DirectLLMAdapter(spec, benchmark.unique_labels.shape[0], log_path=log_path)
    #eval = ContrastiveEval(batch_size)
    eval = TripletEval(batch_size)
    
    
    cluster_state = ClusterState(benchmark, eval, adapter)
    cluster_state.full_recluster(rounds)
