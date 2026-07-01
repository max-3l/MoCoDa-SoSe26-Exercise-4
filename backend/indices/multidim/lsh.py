from typing import List, Union
import numpy as np


class LSH:
    """
    Locality-Sensitive Hashing (LSH) for high dimensional point indexing and querying.
    Uses random hyperplanes to hash vectors into buckets, allowing for efficient approximate nearest neighbor search.
    """
    def __init__(self, num_hash_tables=5, num_planes_per_table=6, dimension=256):
        self.num_hash_tables = num_hash_tables
        self.num_planes_per_table = num_planes_per_table
        self.dimension = dimension
        self.hash_tables = [dict() for _ in range(self.num_hash_tables)]
        self.plane_normals = self._build_random_planes()
        self.all_vectors = {}
    
    def _build_random_planes(self):
        """
        Generate random hyperplanes for hashing.
        Each plane is represented as a random vector of the same dimension as the input vectors.
        """
        planes_for_tables = []
        for _ in range(self.num_hash_tables):
            table_planes = np.random.randn(self.dimension, self.num_planes_per_table)
            table_planes = table_planes / np.linalg.norm(table_planes, axis=0)
            planes_for_tables.append(table_planes)
        return planes_for_tables

    def _hash(self, vector: np.ndarray) -> List[str]:
        """Hash a vector into a list of boolean strings for the respective buckets based on the random planes."""
        hash_bits = []
        for table_planes in self.plane_normals:
            projections = np.dot(vector, table_planes)
            hash_bits.append("".join((projections > 0).astype(int).astype(str)))
        return hash_bits
    
    def _insert(self, key: Union[str, int], vector: np.ndarray):
        """Insert a vector into the LSH index."""
        self.all_vectors[key] = vector
        hash_keys = self._hash(vector)
        for table_idx, hash_key in enumerate(hash_keys):
            if hash_key not in self.hash_tables[table_idx]:
                self.hash_tables[table_idx][hash_key] = []
            self.hash_tables[table_idx][hash_key].append(key)

    def bulk_load(self, vectors: np.ndarray):
        """Insert multiple vectors into the LSH index. Overwrites all currently saved vectors."""
        self.all_vectors = {}
        self.hash_tables = [dict() for _ in range(self.num_hash_tables)]
        for i, vector in enumerate(vectors):
            self._insert(i, vector)

    def query(self, vector: np.ndarray) -> int:
        """Query the LSH index for approximate nearest neighbors of the input vector."""
        hash_keys = self._hash(vector)
        candidate_ids = set()
        for table_idx, hash_key in enumerate(hash_keys):
            if hash_key in self.hash_tables[table_idx]:
                candidate_ids.update(self.hash_tables[table_idx][hash_key])
        if len(candidate_ids) == 0:
            raise RuntimeError("LSH encountered only empty buckets given the query. Try reducing the number of hyperplanes per hashtable.")
        candidate_ids = list(candidate_ids)
        candidate_vectors = [self.all_vectors[candidate_id] for candidate_id in candidate_ids]
        sims = vector@np.array(candidate_vectors).T
        argmax = np.argmax(sims)
        max_id = candidate_ids[argmax]
        return int(max_id)
