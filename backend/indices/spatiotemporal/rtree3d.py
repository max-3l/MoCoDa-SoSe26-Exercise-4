import math
from typing import List

import numpy as np

from backend.data.models import IndexableSpatialObject, MBR
from backend.data.ndShapes import IndexableSpatioTemporalObject
from backend.indices.spatial.rtree import RTree

_EPS = 1e-3

class Wrapped3DObject(IndexableSpatialObject):
    """Wraps an `IndexableSpatioTemporalObject` with a 3D (x, y, t) MBR."""

    def __init__(self, original: IndexableSpatioTemporalObject, t_low: float, t_high: float):
        self.original = original
        self.name = original.name
        self.extras = original.extras
        min2d = original.mbr.min_coordinates
        max2d = original.mbr.max_coordinates
        self.mbr = MBR(
            list(min2d[:2]) + [t_low],
            list(max2d[:2]) + [t_high],
        )
        self.coordinates = np.array([self.mbr.min_coordinates, self.mbr.max_coordinates])

    def intersects(self, other: IndexableSpatialObject) -> bool:
        if isinstance(other, FullExtentQuery):
            return True
        target = other.original if isinstance(other, Wrapped3DObject) else other
        return self.original.intersects(target)


class FullExtentQuery(IndexableSpatialObject):
    def __init__(self, t_low: float, t_high: float):
        self.name = "__full_extent__"
        self.coordinates = None
        self.extras = {}
        self.mbr = MBR([-math.inf, -math.inf, t_low], [math.inf, math.inf, t_high])

    def intersects(self, other: IndexableSpatialObject) -> bool:
        return True


class RTree3DIndex:
    def __init__(self, node_capacity: int = 12) -> None:
        self.rtree = RTree(node_capacity=node_capacity)

    def bulk_load(self, points: List[IndexableSpatioTemporalObject]) -> None:
        if not points:
            return
        wrapped = []
        for p in points:
            assert p.deletion_time is not None, "RTree3DIndex assumes every object has a deletion_time"
            wrapped.append(Wrapped3DObject(p, p.insertion_time, p.deletion_time - _EPS))
        self.rtree.bulk_load(wrapped)

    def unwrap(self, matches: List[Wrapped3DObject]) -> List[IndexableSpatioTemporalObject]:
        return [m.original for m in matches]

    def temporal_query(self, timestep: float) -> List[IndexableSpatioTemporalObject]:
        query = FullExtentQuery(timestep, timestep)
        return self.unwrap(self.rtree.intersection_query(query))

    def temporal_interval_query(self, start_time: float, end_time: float) -> List[IndexableSpatioTemporalObject]:
        query = FullExtentQuery(start_time, end_time)
        return self.unwrap(self.rtree.intersection_query(query))

    def spatio_temporal_query(
        self, geometry: IndexableSpatialObject, timestep: float
    ) -> List[IndexableSpatioTemporalObject]:
        query = Wrapped3DObject(geometry, timestep, timestep)
        return self.unwrap(self.rtree.intersection_query(query))

    def spatio_temporal_interval_query(
        self, geometry: IndexableSpatialObject, start_time: float, end_time: float
    ) -> List[IndexableSpatioTemporalObject]:
        query = Wrapped3DObject(geometry, start_time, end_time)
        return self.unwrap(self.rtree.intersection_query(query))

    def spatial_query(self, geometry: IndexableSpatialObject) -> List[IndexableSpatioTemporalObject]:
        query = Wrapped3DObject(geometry, -math.inf, math.inf)
        return self.unwrap(self.rtree.intersection_query(query))
