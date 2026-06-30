import unittest
import math
from backend.indices.spatial.rtree import RTree
from backend.data.ndShapes import Point, LineString
from backend.filter.spatial.join import indexed_spatial_join_synchronized_tree_traversal

class TestExercise2Join(unittest.TestCase):
    def setUp(self):
        self.rtree_a = RTree(node_capacity=4)
        self.rtree_b = RTree(node_capacity=4)

    def _get_points(self, num, offset=0.0):
        return [Point(name=f"p{i}", coordinates=[float(i) + offset, float(i) + offset]) for i in range(num)]

    # 1. Synchronized Tree Traversal Spatial Join
    def test1_empty_trees(self):
        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        self.assertEqual(len(res), 0)

    def test2_one_empty_tree(self):
        self.rtree_a.bulk_load(self._get_points(5))
        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        self.assertEqual(len(res), 0)

    def test3_no_overlap(self):
        self.rtree_a.bulk_load(self._get_points(5))
        self.rtree_b.bulk_load(self._get_points(5, offset=100.0))
        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        self.assertEqual(len(res), 0)

    def test4_exact_matches(self):
        pts = self._get_points(10)
        self.rtree_a.bulk_load(pts)
        self.rtree_b.bulk_load(pts)
        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        # 10 identical points should result in at least 10 matches (self-matches)
        self.assertGreaterEqual(len(res), 10)

    def test5_partial_overlap(self):
        # A tree of Lines
        l1 = LineString(name="l1", coordinates=[[0.0, 0.0], [2.0, 2.0]])
        l2 = LineString(name="l2", coordinates=[[10.0, 10.0], [12.0, 12.0]])
        self.rtree_a.bulk_load([l1, l2])

        # A tree of Points
        p1 = Point(name="p1", coordinates=[1.0, 1.0]) # Intersects l1
        p2 = Point(name="p2", coordinates=[3.0, 3.0]) # No intersection
        p3 = Point(name="p3", coordinates=[11.0, 11.0]) # Intersects l2
        self.rtree_b.bulk_load([p1, p2, p3])

        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        self.assertEqual(len(res), 2)
        names = {(a.name, b.name) for a, b in res}
        self.assertIn(("l1", "p1"), names)
        self.assertIn(("l2", "p3"), names)

    def test6_asymmetric_heights(self):
        # rtree_a has height 3
        self.rtree_a.bulk_load(self._get_points(30))
        # rtree_b has height 1
        self.rtree_b.bulk_load(self._get_points(3))
        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        self.assertTrue(len(res) > 0)

    def test7_result_uniqueness(self):
        pts = self._get_points(5)
        self.rtree_a.bulk_load(pts)
        self.rtree_b.bulk_load(pts)
        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        unique_res = set((id(a), id(b)) for a, b in res)
        self.assertEqual(len(res), len(unique_res))

    def test8_pruning_efficiency(self):
        self.rtree_a.bulk_load(self._get_points(20))
        self.rtree_b.bulk_load(self._get_points(20, offset=100.0))
        # Since there's no overlap, it should just check roots and exit
        res = indexed_spatial_join_synchronized_tree_traversal(self.rtree_a, self.rtree_b)
        self.assertEqual(len(res), 0)


class TestExercise2BonusNearestNeighbor(unittest.TestCase):
    def setUp(self):
        self.rtree_a = RTree(node_capacity=4)

    def _get_points(self, num):
        return [Point(name=f"p{i}", coordinates=[float(i), float(i)]) for i in range(num)]

    def test1_empty_tree(self):
        query = Point(name="q", coordinates=[0.0, 0.0])
        res = self.rtree_a.nearest_neighbor_query(query)
        self.assertIsNone(res)

    def test2_single_element(self):
        p1 = Point(name="p1", coordinates=[5.0, 5.0])
        self.rtree_a.insert(p1)
        query = Point(name="q", coordinates=[0.0, 0.0])
        res = self.rtree_a.nearest_neighbor_query(query)
        self.assertIsNotNone(res)
        self.assertEqual(res.name, "p1")

    def test3_exact_overlap(self):
        pts = self._get_points(5)
        self.rtree_a.bulk_load(pts)
        query = Point(name="q", coordinates=[2.0, 2.0])
        res = self.rtree_a.nearest_neighbor_query(query)
        self.assertIsNotNone(res)
        self.assertEqual(res.name, "p2")

    def test4_min_dist_to_mbr_correctness(self):
        # We construct a scenario where distance to MBR center is larger than to another point,
        # but distance to MBR boundary is smaller.
        # This tests if pruning uses min_dist correctly.
        l1 = LineString(name="l1", coordinates=[[0.0, 2.0], [10.0, 2.0]]) # MBR is [0, 2] to [10, 2]. Dist from (5,0) is 2. Center is (5,2)
        p1 = Point(name="p1", coordinates=[5.0, 2.5]) # Dist from (5,0) is 2.5
        self.rtree_a.bulk_load([l1, p1])
        query = Point(name="q", coordinates=[5.0, 0.0])
        res = self.rtree_a.nearest_neighbor_query(query)
        self.assertEqual(res.name, "l1")

    def test5_pruning_effectiveness(self):
        # We can't easily assert on internal queue sizes without monkeypatching,
        # but we can ensure it returns correctly in a large tree.
        self.rtree_a.bulk_load(self._get_points(50))
        query = Point(name="q", coordinates=[10.1, 10.1])
        res = self.rtree_a.nearest_neighbor_query(query)
        self.assertEqual(res.name, "p10")

    def test6_correctness_against_brute_force(self):
        pts = self._get_points(20)
        self.rtree_a.bulk_load(pts)
        query = Point(name="q", coordinates=[7.4, 7.4])
        res = self.rtree_a.nearest_neighbor_query(query)
        self.assertIsNotNone(res)
        # Brute force
        best_dist = float('inf')
        best_pt = None
        for p in pts:
            dist = math.sqrt((p.coordinates[0]-7.4)**2 + (p.coordinates[1]-7.4)**2)
            if dist < best_dist:
                best_dist = dist
                best_pt = p

        self.assertEqual(res.name, best_pt.name)

    def test7_equidistant_nodes_no_type_error(self):
        rtree = RTree(node_capacity=2)
        pts = [
            Point(name="right", coordinates=[ 1.0,  0.0]),
            Point(name="left",  coordinates=[-1.0,  0.0]),
            Point(name="up",    coordinates=[ 0.0,  1.0]),
            Point(name="down",  coordinates=[ 0.0, -1.0]),
        ]
        rtree.bulk_load(pts)
        query = Point(name="q", coordinates=[0.0, 0.0])

        res = rtree.nearest_neighbor_query(query)
        self.assertIsNotNone(res)
        self.assertIn(res.name, {"right", "left", "up", "down"})

if __name__ == '__main__':
    unittest.main()
