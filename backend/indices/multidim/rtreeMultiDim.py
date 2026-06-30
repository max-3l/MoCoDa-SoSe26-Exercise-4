from typing import Dict
from sklearn.decomposition import PCA
from typing import Union, List
from backend.indices.spatial.rtree import RTree
import numpy as np
from backend.data.models import Point, NDPoint


class RTreeVectorIndexReducedDimensionality:
    """
    R-tree based vector index for spatial indexing of high-dimensional vectors. Use PCA to reduce dimensionality to three dimensions before indexing to improve query performance.
    Each dimensionality reduced vector is treated as a point in a three-dimensional space, and the R-tree is used to index their MBRs (which are just the low-dimensional points themselves).
    """
    def __init__(self):
        raise NotImplementedError("RTreeVectorIndexReducedDimensionality class not implemented yet.")

    def bulk_load(self, vectors: np.ndarray):
        """Insert multiple vectors into the R-tree index. Overwrites existing."""
        raise NotImplementedError("Bulk load method not implemented yet.")


    def query(self, vector: np.ndarray) -> int:
        """Query the R-tree index for approximate nearest neighbors of the input vector."""
        raise NotImplementedError("Query method not implemented yet.")

class RTreeVectorIndexFullDimensionality:
    """
    R-tree based vector index for spatial indexing of high-dimensional vectors.
    Each vector is treated as a point in high-dimensional space, and the R-tree is used to index their MBRs (which are just the points themselves).
    """
    def __init__(self):
        raise NotImplementedError("RTreeVectorIndexFullDimensionality class not implemented yet.")

    def bulk_load(self, vectors: np.ndarray):
        """Insert multiple vectors into the R-tree index."""
        raise NotImplementedError("Bulk load method not implemented yet.")

    def query(self, vector: np.ndarray) -> int:
        """Query the R-tree index for approximate nearest neighbors of the input vector."""
        raise NotImplementedError("Query method not implemented yet.")
