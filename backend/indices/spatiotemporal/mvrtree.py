from typing import Dict, List, Optional

from backend.data.ndShapes import IndexableSpatialObject, IndexableSpatioTemporalObject

import _mvrtree


class MVRTreeIndex:
    """
    Wrapper around libspatialindex's native MVRTree (multi-version R-tree),
    reached through the pybind11 extension module `_mvrtree` built from
    `native/mvrtree`.

    `_mvrtree.MVRTreeHandle(dimension, capacity)` gives you a native handle
    with three operations; inspect them at a Python prompt with
    `help(_mvrtree.MVRTreeHandle)` (or `.insert.__doc__` etc.) to read their
    exact semantics in full. These matter for getting this class right:

    - `.insert(id, low, high, t)`: opens a version of `id` that becomes
      visible strictly *after* `t` (not at `t` itself).
    - `.remove(id, low, high, t)`: closes the version of `id` opened by a
      matching insert(). It stops being visible *at* `t` and after.
    - `.intersects(low, high, t_start, t_end) -> list[int]`: returns ids
      whose box intersects [low, high] and whose validity window overlaps
      [t_start, t_end], both endpoints inclusive.

    This exercise's data model wants the opposite convention at the
    endpoints: an object should be visible starting *at* (inclusive) its
    `insertion_time`, and should stop being visible *at* (exclusive) its
    `deletion_time`. See `test_insertion_time_is_inclusive` and
    `test_deletion_time_is_exclusive` in
    tests/test_ex4_mvrtree_rtree3d.py. Reconciling that mismatch with the
    native library's own endpoint conventions is the core of this exercise.

    The native tree also requires every insert()/remove() call across the
    whole tree to be applied in non-decreasing time order.
    """

    def __init__(self, capacity: int = 12) -> None:
        raise NotImplementedError("MVRTreeIndex.__init__ is not implemented yet.")

    def bulk_load(self, points: List[IndexableSpatioTemporalObject]) -> None:
        """
        Load every point into the MVRTree.

        TODO(MVR-Tree): Every point has a concrete `deletion_time` for this
        exercise (unlike HRTree's `None` = "never deleted"). You will
        need to reconcile the native library's own endpoint
        conventions (see the class docstring) with this exercise's
        insertion-inclusive / deletion-exclusive semantics, and remember
        the mapping from the integer ids `_mvrtree` deals in back to the
        actual point objects for `temporal_query` etc. to return. Maybe
        you can take a hint from the 3D Rtree's convention conversion as a
        hint for how to do this.

        Arguments:
            points (List[IndexableSpatioTemporalObject]): The list of points to load into the MVRTree.
        """
        raise NotImplementedError("MVRTreeIndex.bulk_load is not implemented yet.")

    def temporal_query(self, timestep: float) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which exist at the specified timestep.

        TODO(MVR-Tree temporal query): You will need to reconcile the native library's own endpoint
        conventions (see the class docstring) with this exercise's insertion-inclusive / deletion-exclusive semantics, and remember
        the mapping from the integer ids `_mvrtree` deals in back to the actual point objects for `temporal_query` etc. to return.

        Arguments:
            timestep (float): The timestep at which to perform the query.

        Returns:
            A list of spatial objects that exist at the specified timestep.
        """
        raise NotImplementedError("MVRTreeIndex.temporal_query is not implemented yet.")

    def temporal_interval_query(self, start_time: float, end_time: float) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which exist in the specified time interval.

        TODO(MVR-Tree temporal interval query): You will need to reconcile the native library's own endpoint
        conventions (see the class docstring) with this exercise's insertion-inclusive / deletion-exclusive semantics, and remember
        the mapping from the integer ids `_mvrtree` deals in back to the actual point objects for `temporal_query` etc. to return.

        Arguments:
            start_time (float): The start of the time interval.
            end_time (float): The end of the time interval.

        Returns:
            A list of spatial objects that exist in the specified time interval.
        """
        raise NotImplementedError("MVRTreeIndex.temporal_interval_query is not implemented yet.")

    def spatio_temporal_query(
        self, geometry: IndexableSpatialObject, timestep: float
    ) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which intersect with the query geometry at a specific timestep.

        TODO(MVR-Tree spatiotemporal query): You will need to reconcile the native library's own endpoint
        conventions (see the class docstring) with this exercise's insertion-inclusive / deletion-exclusive semantics, and remember
        the mapping from the integer ids `_mvrtree` deals in back to the actual point objects for `temporal_query` etc. to return.


        Arguments:
            geometry (IndexableSpatialObject): The spatial object to query against.
            timestep (float): The timestep at which to perform the query.

        Returns:
            A list of spatial objects that intersect with the query geometry at the specified timestep.
        """
        raise NotImplementedError("MVRTreeIndex.spatio_temporal_query is not implemented yet.")

    def spatio_temporal_interval_query(
        self, geometry: IndexableSpatialObject, start_time: float, end_time: float
    ) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which intersect with the query geometry across a time interval.

        TODO(MVR-Tree spatiotemporal interval query): You will need to reconcile the native library's own endpoint
        conventions (see the class docstring) with this exercise's insertion-inclusive / deletion-exclusive semantics, and remember
        the mapping from the integer ids `_mvrtree` deals in back to the actual point objects for `temporal_query` etc. to return.

        Arguments:
            geometry (IndexableSpatialObject): The spatial object to query against.
            start_time (float): The start of the time interval.
            end_time (float): The end of the time interval.

        Returns:
            List[IndexableSpatioTemporalObject]: A list of spatial objects that intersect with the query geometry across the specified time interval.
        """
        raise NotImplementedError("MVRTreeIndex.spatio_temporal_interval_query is not implemented yet.")

    def spatial_query(self, geometry: IndexableSpatialObject) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which intersect with the query geometry across all timesteps.

        Arguments:
            geometry (IndexableSpatialObject): The spatial object to query against.

        Returns:
            List[IndexableSpatioTemporalObject]: A list of spatial objects that intersect with the query geometry.
        """
        raise NotImplementedError("MVRTreeIndex.spatial_query is not implemented yet.")
