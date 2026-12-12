import numpy as np
import polars as pl
import pytest

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

import src.utils.data.benchmarks as benchmark_module
from src.utils.data.benchmarks import (
    Benchmark,
    EmbeddingBenchmark,
    MixedEmbeddingBenchmark,
    PokemonModalityBenchmark,
)
from src.utils.modality import Modality

def install_fake_lancedb(monkeypatch, frame, table_names=("items",)):
    class SearchResult:
        def to_polars(self):
            return frame

    class Table:
        def search(self):
            return SearchResult()

    class Database:
        def table_names(self):
            return list(table_names)

        def open_table(self, table_name):
            assert table_name in table_names
            return Table()

    monkeypatch.setattr(benchmark_module.lancedb, "connect", lambda _: Database())

'''
    tests to see if the benchmarks filter out categories that aren't specified and the seeds are deterministic
'''
def test_embedding_benchmark_filters_categories_and_repeats_test_split(monkeypatch, tmp_path):
    frame = pl.DataFrame({
        "vector": pl.Series(
            "vector",
            [[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]],
            dtype=pl.Array(pl.Float64, shape=(2,)),
        ),
        "label": ["red", "blue", "green", "red"],
    })
    install_fake_lancedb(monkeypatch, frame)

    first = EmbeddingBenchmark(
        tmp_path, "items", "vector", "label", test_fraction=0.5,
        categories=["red", "blue"], seed=11,
    )
    second = EmbeddingBenchmark(
        tmp_path, "items", "vector", "label", test_fraction=0.5,
        categories=["red", "blue"], seed=11,
    )

    assert first.embeddings.shape == (3, 2)
    assert first.true_labels.tolist() == ["red", "blue", "red"]
    assert first.ids.tolist() == [0, 1, 3]
    assert first.test_mask.sum() == 2
    assert first.test_items == set(np.flatnonzero(first.test_mask))
    assert np.array_equal(first.test_mask, second.test_mask)

'''
    tests whether the benchmark will pickout missing items that are necessary
'''
def test_load_df_reports_missing_tables_and_columns(monkeypatch, tmp_path):
    install_fake_lancedb(monkeypatch, pl.DataFrame({"label": ["x"]}), table_names=())
    benchmark = Benchmark(tmp_path, "missing", "label")

    with pytest.raises(ValueError, match="does not contain table"):
        benchmark.load_df({"label"})

    benchmark = Benchmark(tmp_path, "items", "label")
    install_fake_lancedb(monkeypatch, pl.DataFrame({"label": ["x"]}))
    with pytest.raises(ValueError, match="Missing items columns"):
        benchmark.load_df({"vector"})

'''
    tests to see that the benchmarks uses both modalities when specified and only one embedding per example
'''
def test_mixed_embedding_benchmark_selects_one_modality_per_row(monkeypatch, tmp_path):
    vectors_a = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
    vectors_b = [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]]
    frame = pl.DataFrame({
        "image_vector": vectors_a,
        "text_vector": vectors_b,
        "label": ["a", "b", "a"],
    })
    install_fake_lancedb(monkeypatch, frame)

    benchmark = MixedEmbeddingBenchmark(
        tmp_path, "items", ["image_vector", "text_vector"], "label", seed=5
    )

    assert benchmark.embeddings.shape == (3, 2)
    for row, actual in enumerate(benchmark.embeddings):
        assert any(np.array_equal(actual, candidate) for candidate in (vectors_a[row], vectors_b[row]))

'''
    tests to see if the benchmarks redacts the names of pokemone
'''
def test_pokemon_text_benchmark_redacts_item_and_other_names(monkeypatch, tmp_path):
    frame = pl.DataFrame({
        "name": ["Pikachu", "Raichu", "Mew"],
        "description": [
            "Pikachu met Raichu. Mew watches.",
            "Raichu returns.",
            "Mew evolves.",
        ],
        "label": ["electric", "electric", "psychic"],
    })
    install_fake_lancedb(monkeypatch, frame, table_names=("pokemon",))

    benchmark = PokemonModalityBenchmark(
        tmp_path, "description", Modality.TEXT, "label", seed=2
    )

    assert benchmark.items[0].text == "This Pokémon met another Pokémon. Another Pokémon watches."
    assert benchmark.items[1].text == "This Pokémon returns."
    assert benchmark.items[2].text == "This Pokémon evolves."
    assert [item.idx for item in benchmark.items] == [0, 1, 2]

'''
    tests to see if the benchmarks correctly construct image paths
'''
def test_pokemon_image_benchmark_builds_item_paths(monkeypatch, tmp_path):
    frame = pl.DataFrame({
        "name": ["Pikachu", "Raichu"],
        "image_path": ["images/pikachu.png", "images/raichu.png"],
        "label": ["electric", "electric"],
    })
    install_fake_lancedb(monkeypatch, frame, table_names=("pokemon",))

    benchmark = PokemonModalityBenchmark(
        tmp_path, "image_path", Modality.IMAGE, "label", seed=1
    )

    assert [item.image_path.name for item in benchmark.items] == ["pikachu.png", "raichu.png"]
    assert all(item.text is None for item in benchmark.items)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))