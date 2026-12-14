"""What is being clustered, and the simulated user who gives feedback.

Both come from Kolade's src/utils framework, exactly as experiments/run_benchmarks.py uses them for the triplet
learning and contrastive loss models: the items, labels and held-out test set are a PokemonBenchmark, the feedback is
TripletEval.sample_triplets (the triplet learning model's simulated user), and the fixed AUC pairs are ClusterState's.
So every LLM run is scored on the same terms as those models.

Nothing in this file talks to an LLM.

Usage:
    sel = select_items("color", ["red", "blue"], seed=0, test_fraction=0.2)    # the 261 items of benchmark 1
    anchor, triplets = next_feedback(sel, predicted_clusters, 32)
"""

from __future__ import annotations

import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:          # so `src.utils` imports from anywhere
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.data.benchmarks import PokemonBenchmark, TestBenchmark  # noqa: E402
from src.utils.eval import TripletEval  # noqa: E402
from src.utils.state import ClusterState  # noqa: E402

MANIFEST = REPO_ROOT / "data" / "pokemon_data" / "manifest.jsonl"   # dex_num -> image path + description
METADATA = REPO_ROOT / "data" / "pokemon_data" / "metadata.jsonl"   # every Pokémon name (for redaction)


# ---------- items ----------

@dataclass
class Item:
    """One Pokémon as the harness sees it: what the LLM may see (anon_id, image, redacted text) and what it may
    not (name, label)."""
    idx: int            # row in the selected set; labels, feedback triplets and vectors all use this index
    anon_id: str        # the only name the LLM ever sees, e.g. "item_317"
    dex_num: str
    name: str           # real name: logged for us, never shown to the LLM
    label: str          # hidden ground truth (e.g. its colour), never shown to the LLM
    image_path: Path
    text: str           # its written description, with every Pokémon name redacted


@dataclass
class Selection:
    """Everything about the dataset one run uses."""
    items: list[Item]
    y: np.ndarray                # true labels, one per item
    test_mask: np.ndarray        # True = held-out item: never in any hint, only used for test metrics
    auc_pairs: np.ndarray | None # fixed pairs of test items for test_pair_auc
    benchmark: TestBenchmark     # the items' labels and test split
    feedback: TripletEval        # the simulated user (sample_triplets, drawing from feedback.rng)
    n_classes: int               # number of true classes: k for --clusters k


def select_items(column: str = "color", categories: list[str] | None = ("red", "blue"), seed: int = 0,
                 test_fraction: float = 0.2, db: Path | None = None) -> Selection:
    """The items of a PokemonBenchmark built exactly as run_benchmarks.py builds it (categories=None:
    every value of `column`), with each item's image, redacted text and anonymous id attached."""
    db = db or (REPO_ROOT / "data" / "pokemon_db")
    benchmark = PokemonBenchmark(db, "image_vector", column, test_fraction,       # the vectors are unused
                                 categories=list(categories) if categories else None, seed=seed)
    y, test_mask = benchmark.true_labels.astype(str), benchmark.test_mask
    auc_pairs = ClusterState(benchmark, eval=None, adapter=None, verbose=False).auc_pairs        # the pairs the triplet learning runs use
    # dex number and name of each selected row (benchmark.ids = its rows in the table)
    table = benchmark.load_df({"dex_num", "name"}).select(["dex_num", "name"]).to_dicts()
    metadata = [table[i] for i in benchmark.ids]

    manifest = {row["dex_num"]: row for row in map(json.loads, MANIFEST.open(encoding="utf-8"))}
    redact = make_redactor()
    # Anonymous ids come from a seeded random permutation. Numbering in dex order would leak
    # evolution families (neighbouring numbers are usually the same family, often the same colour).
    # [seed, 3]: a random stream of its own, separate from the test split's and the feedback's.
    perm = np.random.default_rng([seed, 3]).permutation(len(y))
    items = []
    for i, meta in enumerate(metadata):
        row = manifest.get(meta["dex_num"])
        if row is None:
            raise RuntimeError(f"dex {meta['dex_num']} ({meta['name']}) has no manifest entry / image")
        image_path = REPO_ROOT / row["image_path"]
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        items.append(Item(idx=i, anon_id=f"item_{perm[i]:03d}", dex_num=meta["dex_num"], name=meta["name"],
                          label=str(y[i]), image_path=image_path, text=redact(row["text"], row["name"])))
    return Selection(items, y, test_mask, auc_pairs, benchmark, make_feedback(benchmark, seed),
                     len(benchmark.unique_labels))


def make_feedback(benchmark: TestBenchmark, seed: int) -> TripletEval:
    """The simulated user: a TripletEval seeded like run_benchmarks.py's, told which items are held out
    (its update() would set this, but the LLM harness only calls sample_triplets)."""
    feedback = TripletEval(seed=seed)
    feedback.test_items = benchmark.test_items
    return feedback


def make_redactor():
    """Return redact(text, own_name). It replaces the item's own name with "this Pokémon" and every
    other Pokémon name with "another Pokémon", so the text gives away neither the item's identity nor
    its evolution family. Names shorter than 3 characters are skipped (they would match ordinary words)."""
    names = sorted({row["name"] for row in map(json.loads, METADATA.open(encoding="utf-8"))}, key=len, reverse=True)
    names = [n for n in names if len(n) >= 3]
    # longest names first, so "Mewtwo" is matched before "Mew"; (?<!\w)/(?!\w) = whole words only
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in names) + r")(?!\w)", flags=re.I)

    def replace(m, own_name):
        """The replacement for one matched name: 'this Pokémon' for the item's own name, else 'another Pokémon'."""
        word = "this Pokémon" if m.group(0).lower() == own_name.lower() else "another Pokémon"
        before = m.string[:m.start()].rstrip()
        # capitalize at the start of the text or of a sentence
        return word[0].upper() + word[1:] if not before or before[-1] in ".!?" else word

    def redact(text: str, own_name: str) -> str:
        """text with every Pokémon name replaced (own_name = the item's own name)."""
        return pattern.sub(lambda m: replace(m, own_name), text)

    return redact


def load_png(path: Path, px: int, cache_dir: Path) -> bytes:
    """The image at `path` shrunk so its longest side is `px` pixels, as PNG bytes. Cached on disk
    under cache_dir/img_<px>/, so each size is only computed once."""
    cached = cache_dir / f"img_{px}" / (path.stem + ".png")
    if cached.exists():
        return cached.read_bytes()
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((px, px), PILImage.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(buf.getvalue())
    return buf.getvalue()


# ---------- the simulated user ----------

def next_feedback(sel: Selection, predicted: np.ndarray, triplets_per_round: int):
    """One round of hints: TripletEval.sample_triplets, the feedback the triplet learning model gets.

    It picks one training item A that is clustered together with an item of a different true class, and
    returns (anchor, triplets): up to `triplets_per_round` (A, P, N) index triplets meaning "A should be
    closer to P than to N", with P another item of A's own true class and N an item of that other class.
    P and N are picked by true class, not by cluster. Held-out test items never appear.
    None = nothing left to fix. (The runs in results/llm_experimentation/ were made with an earlier, also
    label-correct version of this sampler; see "Feedback" in the README.)"""
    sel.feedback.triplets_per_round = triplets_per_round
    triplets = sel.feedback.sample_triplets(predicted, sel.benchmark.true_labels)
    if not triplets:
        return None
    triplets = [tuple(int(i) for i in t) for t in triplets]
    return triplets[0][0], triplets


def render_triplets(triplets, items: list[Item]) -> list[str]:
    """Each (A, P, N) triplet as the sentence the LLM reads."""
    return [f"{items[a].anon_id} should be closer to {items[p].anon_id} than to {items[n].anon_id}"
            for a, p, n in triplets]
