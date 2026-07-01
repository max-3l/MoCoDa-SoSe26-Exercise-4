import unittest

from backend.indices.spatiotemporal.mvrtree import MVRTreeIndex
from backend.indices.spatiotemporal.rtree3d import RTree3DIndex
from tests.test_ex4_hrtree import box, make_point, temporal_points

FAR_FUTURE = 1_000_000


def alive_names(points, t):
    """Names of points alive at timestamp ``t``: inserted <= t and not yet deleted."""
    return {p.name for p in points if p.insertion_time <= t < p.deletion_time}


def alive_in_interval_names(points, start, end):
    """Names of points alive at *some* integer timestamp in [start, end]."""
    return {p.name for p in points if any(p.insertion_time <= t < p.deletion_time for t in range(start, end + 1))}


def intersecting_names(points, query, t=None, start=None, end=None):
    if t is not None:
        candidates = [p for p in points if p.name in alive_names(points, t)]
    elif start is not None:
        candidates = [p for p in points if p.name in alive_in_interval_names(points, start, end)]
    else:
        candidates = points
    return {p.name for p in candidates if p.intersects(query)}


INDEX_FACTORIES = {
    "MVRTreeIndex": lambda: MVRTreeIndex(capacity=10),
    "RTree3DIndex": lambda: RTree3DIndex(node_capacity=4),
}


class IndexInterfaceTestsMixin:
    """Shared test bodies; each subclass binds `INDEX_FACTORY`."""

    INDEX_FACTORY = None

    def new_index(self):
        return self.INDEX_FACTORY()

    def names(self, points):
        return {p.name for p in points}

    def test_temporal_query_matches_bruteforce(self):
        pts = temporal_points([(10, 0, FAR_FUTURE), (5, 1, FAR_FUTURE), (3, 0, 2), (4, 2, FAR_FUTURE)])
        idx = self.new_index()
        idx.bulk_load(pts)
        for t in (0, 1, 2, 3):
            with self.subTest(t=t):
                self.assertEqual(self.names(idx.temporal_query(t)), alive_names(pts, t))

    def test_temporal_interval_query_matches_bruteforce(self):
        pts = temporal_points([(10, 0, FAR_FUTURE), (5, 1, FAR_FUTURE), (3, 0, 2), (4, 2, FAR_FUTURE)])
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertEqual(
            self.names(idx.temporal_interval_query(0, 2)),
            alive_in_interval_names(pts, 0, 2),
        )
        self.assertEqual(
            self.names(idx.temporal_interval_query(1, 1)),
            alive_in_interval_names(pts, 1, 1),
        )

    def test_deletion_time_is_exclusive(self):
        pts = [make_point("p", 0, 0, insertion_time=0, deletion_time=10)]
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertEqual(self.names(idx.temporal_query(9)), {"p"})
        self.assertEqual(self.names(idx.temporal_query(10)), set())

    def test_insertion_time_is_inclusive(self):
        pts = [make_point("p", 0, 0, insertion_time=5, deletion_time=10)]
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertEqual(self.names(idx.temporal_query(5)), {"p"})
        self.assertEqual(self.names(idx.temporal_query(4)), set())

    def test_spatio_temporal_query_matches_bruteforce(self):
        pts = temporal_points([(20, 0, FAR_FUTURE), (10, 1, FAR_FUTURE), (6, 0, 2)])
        idx = self.new_index()
        idx.bulk_load(pts)
        q = box(1, 1, 4, 4)
        for t in (0, 1, 2):
            with self.subTest(t=t):
                self.assertEqual(
                    self.names(idx.spatio_temporal_query(q, t)),
                    intersecting_names(pts, q, t=t),
                )

    def test_spatio_temporal_interval_query_matches_bruteforce(self):
        pts = temporal_points([(20, 0, FAR_FUTURE), (10, 1, FAR_FUTURE), (6, 0, 2)])
        idx = self.new_index()
        idx.bulk_load(pts)
        q = box(1, 1, 4, 4)
        self.assertEqual(
            self.names(idx.spatio_temporal_interval_query(q, 0, 2)),
            intersecting_names(pts, q, start=0, end=2),
        )

    def test_spatial_query_ignores_time(self):
        pts = temporal_points([(20, 0, FAR_FUTURE), (10, 1, 3), (6, 5, FAR_FUTURE)])
        idx = self.new_index()
        idx.bulk_load(pts)
        q = box(0, 0, 6, 6)
        self.assertEqual(
            self.names(idx.spatial_query(q)),
            intersecting_names(pts, q),
        )

    def test_empty_bulk_load(self):
        idx = self.new_index()
        idx.bulk_load([])
        self.assertEqual(self.names(idx.temporal_query(0)), set())


class TestMVRTreeIndex(IndexInterfaceTestsMixin, unittest.TestCase):
    INDEX_FACTORY = staticmethod(INDEX_FACTORIES["MVRTreeIndex"])


class TestRTree3DIndex(IndexInterfaceTestsMixin, unittest.TestCase):
    INDEX_FACTORY = staticmethod(INDEX_FACTORIES["RTree3DIndex"])


if __name__ == "__main__":
    unittest.main()
