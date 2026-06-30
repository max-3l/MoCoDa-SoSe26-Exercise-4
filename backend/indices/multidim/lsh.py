from typing import List, Union
import numpy as np


class LSH:
    """
    Locality-Sensitive Hashing (LSH) for high dimensional point indexing and querying.
    Uses random hyperplanes to hash vectors into buckets, allowing for efficient approximate nearest neighbor search.
    """
    def __init__(self, num_hash_tables=5, num_planes_per_table=6, dimension=256):
        raise NotImplementedError("LSH class not implemented yet.")
 
    def bulk_load(self, vectors: np.ndarray):
        """Insert multiple vectors into the LSH index. Overwrites all currently saved vectors."""
        raise NotImplementedError("Bulk load method not implemented yet.")

    def query(self, vector: np.ndarray) -> int:
        """Query the LSH index for approximate nearest neighbors of the input vector."""
        raise NotImplementedError("LSH query method not implemented yet.")
