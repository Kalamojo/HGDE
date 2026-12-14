from enum import Enum


class Modality(Enum):
    """Class for Item Modality
    
    Specifies the data formats that are alternatives to raw content embeddings for embedding Adapters. Supports Text and Images.

    Consumers:

    `ModalityBenchmark:Benchmark` -> used to specify and create Items in `load_data`
    `LLMAdapter:EmbeddingAdapter` -> used to control the representation of Items in the following prompt methods:
                                  -> `system_prompt`
                                  -> `goal_prompt`
                                  -> `predict_prompt`
                                  -> `item_parts`
    """
    TEXT = 1
    IMAGE = 2
