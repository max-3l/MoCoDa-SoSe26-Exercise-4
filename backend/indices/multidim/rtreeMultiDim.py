from sklearn.decomposition import PCA
from backend.indices.spatial.rtree import RTree
import numpy as np
from backend.data.models import NDPoint


class RTreeVectorIndexReducedDimensionality:
    """
    R-tree based vector index for spatial indexing of high-dimensional vectors. Use PCA to reduce dimensionality to three dimensions before indexing to improve query performance.
    Each dimensionality reduced vector is treated as a point in a three-dimensional space, and the R-tree is used to index their MBRs (which are just the low-dimensional points themselves).
    """
    def __init__(self):
        self.rtree = RTree(node_capacity=12)
        self.dimensionality_reduction = PCA(n_components=3)

    def bulk_load(self, vectors: np.ndarray):
        """Insert multiple vectors into the R-tree index. Overwrites existing."""
        self.rtree = RTree(node_capacity=12)
        self.dimensionality_reduction.fit(vectors)
        reduced_vectors = self.dimensionality_reduction.transform(vectors)
        reduced_vectors = reduced_vectors / np.linalg.norm(reduced_vectors, axis=1, keepdims=True)  # Normalize reduced vectors
        assert len(reduced_vectors) == len(vectors), "Dimensionality reduction should produce the same number of vectors."

        self.rtree.bulk_load([
            NDPoint(name=str(i), coordinates=reduced_vector)
            for i, reduced_vector in enumerate(reduced_vectors)
        ])

    def query(self, vector: np.ndarray) -> int:
        """Query the R-tree index for approximate nearest neighbors of the input vector."""
        vector_reduced = self.dimensionality_reduction.transform(vector.reshape(1, -1))[0]
        vector_reduced = vector_reduced / np.linalg.norm(vector_reduced)  # Normalize the reduced vector
        query_point = NDPoint(name="query_point", coordinates=vector_reduced)
        nearest_neighbor = self.rtree.nearest_neighbor_query(query_point)
        if nearest_neighbor is None:
            raise RuntimeError("Did not find a nearest neighbor. Either the method nearest_neighbor_query is bugged, or the tree is empty.")
        return int(nearest_neighbor.name)

class RTreeVectorIndexFullDimensionality:
    """
    R-tree based vector index for spatial indexing of high-dimensional vectors.
    Each vector is treated as a point in high-dimensional space, and the R-tree is used to index their MBRs (which are just the points themselves).
    """
    def __init__(self):
        self.rtree = RTree(node_capacity=12)

    def bulk_load(self, vectors: np.ndarray):
        """Insert multiple vectors into the R-tree index."""
        self.rtree = RTree(node_capacity=12)
        self.rtree.bulk_load([
            NDPoint(name=str(i), coordinates=full_vector)
            for i, full_vector in enumerate(vectors)
        ])

    def query(self, vector: np.ndarray) -> int:
        """Query the R-tree index for approximate nearest neighbors of the input vector."""
        query_point = NDPoint(name="query_point", coordinates=vector)
        nearest_neighbor = self.rtree.nearest_neighbor_query(query_point)
        if nearest_neighbor is None:
            raise RuntimeError("Did not find a neaerest neighbor. Either the method nearest_neighbor_query is bugged, or the tree is empty.")
        return int(nearest_neighbor.name)
