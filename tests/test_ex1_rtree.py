import unittest
import numpy as np
from backend.indices.spatial.rtree import RTree, Node
from backend.data.ndShapes import Point, Polygon

class TestExercise1RTree(unittest.TestCase):
    def setUp(self):
        self.rtree = RTree(node_capacity=4)
        
    def _get_points(self, num):
        return [Point(name=f"p{i}", coordinates=[float(i), float(i)]) for i in range(num)]

    # 1. Insertion
    def test_T1_1_empty_tree_insertion(self):
        p = Point(name="p1", coordinates=[1.0, 1.0])
        self.rtree.insert(p)
        self.assertEqual(len(self.rtree.root.children), 1)
        self.assertIn(p, self.rtree.root.children)

    def test_T1_2_leaf_insertion(self):
        for p in self._get_points(3):
            self.rtree.insert(p)
        self.assertEqual(len(self.rtree.root.children), 3)
        self.assertIsNotNone(self.rtree.root.mbr)

    def test_T1_3_heuristic_check(self):
        # We need a tree with at least two internal nodes
        p1 = Point(name="p1", coordinates=[0.0, 0.0])
        p2 = Point(name="p2", coordinates=[1.0, 1.0])
        p3 = Point(name="p3", coordinates=[10.0, 10.0])
        p4 = Point(name="p4", coordinates=[11.0, 11.0])
        self.rtree.bulk_load([p1, p2, p3, p4])
        
        # New point closer to p1, p2
        p_new = Point(name="p_new", coordinates=[0.5, 0.5])
        leaf = self.rtree._choose_leaf(p_new)
        self.assertIn(p1, leaf.children)
        self.assertIn(p2, leaf.children)

    def test_T1_4_node_split(self):
        for p in self._get_points(5):
            self.rtree.insert(p)
        # Should have split
        self.assertEqual(len(self.rtree.root.children), 2)
        for child in self.rtree.root.children:
            self.assertIsInstance(child, Node)
            self.assertGreaterEqual(len(child.children), self.rtree.node_capacity // 2)

    def test_T1_5_split_propagation(self):
        # Insert enough to cause root to split (height increase)
        for p in self._get_points(20):
            self.rtree.insert(p)
        # Assuming capacity 4, 20 items will definitely increase height
        self.assertIsInstance(self.rtree.root.children[0], Node)
        self.assertIsInstance(self.rtree.root.children[0].children[0], Node)

    def test_T1_6_mbr_update(self):
        for p in self._get_points(5):
            self.rtree.insert(p)
        for child in self.rtree.root.children:
            self.assertIsNotNone(child.mbr)
            # MBR should encompass all children
            for grand_child in child.children:
                self.assertTrue(child.mbr.intersects(grand_child.mbr))

    def test_T1_7_identical_geometries(self):
        p1 = Point(name="dup1", coordinates=[1.0, 1.0])
        p2 = Point(name="dup2", coordinates=[1.0, 1.0])
        p3 = Point(name="dup3", coordinates=[1.0, 1.0])
        p4 = Point(name="dup4", coordinates=[1.0, 1.0])
        p5 = Point(name="dup5", coordinates=[1.0, 1.0])
        for p in [p1, p2, p3, p4, p5]:
            self.rtree.insert(p)
        self.assertEqual(self.rtree.size(), 5)

    def test_T1_8_tree_size_constraint(self):
        pts = self._get_points(10)
        for p in pts:
            self.rtree.insert(p)
        self.assertEqual(self.rtree.size(), 10)

    # 2. Deletion
    def test_T2_1_simple_deletion(self):
        pts = self._get_points(4)
        for p in pts:
            self.rtree.insert(p)
        self.rtree.delete(pts[0])
        self.assertEqual(self.rtree.size(), 3)
        self.assertNotIn(pts[0], self.rtree.all_points())

    def test_T2_2_missing_item(self):
        pts = self._get_points(3)
        for p in pts:
            self.rtree.insert(p)
        p_missing = Point(name="missing", coordinates=[100.0, 100.0])
        try:
            self.rtree.delete(p_missing)
        except Exception as e:
            self.fail(f"Deletion of missing item raised exception: {e}")

    def test_T2_3_node_underflow_and_condense(self):
        pts = self._get_points(5)
        for p in pts:
            self.rtree.insert(p)
        # Root has 2 children (nodes). We delete from one to cause underflow.
        # Find a leaf and delete until underflow.
        leaf = self.rtree.root.children[0]
        while len(leaf.children) >= (self.rtree.node_capacity // 2):
            self.rtree.delete(leaf.children[0])
        self.assertNotIn(leaf, self.rtree.root.children)

    def test_T2_4_orphan_reinsertion(self):
        pts = self._get_points(6)
        for p in pts:
            self.rtree.insert(p)
        to_delete = self.rtree.root.children[0].children[0]
        self.rtree.delete(to_delete)
        self.assertEqual(self.rtree.size(), 5)

    def test_T2_5_cascading_reinsertion(self):
        pts = self._get_points(17)
        for p in pts:
            self.rtree.insert(p)
        to_delete = pts[0]
        self.rtree.delete(to_delete)
        self.assertEqual(self.rtree.size(), 16)

    def test_T2_6_height_reduction(self):
        pts = self._get_points(5)
        for p in pts:
            self.rtree.insert(p)
        # Delete until only 4 left -> should be 1 root leaf node
        self.rtree.delete(pts[0])
        self.assertTrue(self.rtree.root.is_leaf())

    def test_T2_7_leaf_finding_accuracy(self):
        p1 = Point(name="p1", coordinates=[1.0, 1.0])
        p2 = Point(name="p2", coordinates=[1.0, 1.0])
        self.rtree.insert(p1)
        self.rtree.insert(p2)
        leaf = self.rtree._find_leaf(self.rtree.root, p1)
        self.assertIn(p1, leaf.children)
        self.rtree.delete(p1)
        self.assertNotIn(p1, self.rtree.all_points())
        self.assertIn(p2, self.rtree.all_points())

    def test_T2_8_root_node_exemption(self):
        pts = self._get_points(2)
        for p in pts:
            self.rtree.insert(p)
        self.rtree.delete(pts[0])
        # Root can have < capacity//2
        self.assertEqual(len(self.rtree.root.children), 1)

    # 3. Bulk Loading
    def test_T3_1_small_batch(self):
        pts = self._get_points(3)
        self.rtree.bulk_load(pts)
        self.assertTrue(self.rtree.root.is_leaf())
        self.assertEqual(len(self.rtree.root.children), 3)

    def test_T3_2_str_sorting_correctness(self):
        pts = self._get_points(20)
        self.rtree.bulk_load(pts)
        self.assertEqual(self.rtree.size(), 20)

    def test_T3_3_fill_rate_validation(self):
        pts = self._get_points(20)
        self.rtree.bulk_load(pts)
        def validate_fill(node):
            if node != self.rtree.root and not node.is_leaf():
                self.assertGreaterEqual(len(node.children), self.rtree.node_capacity // 2)
            if not node.is_leaf():
                for child in node.children:
                    validate_fill(child)
        validate_fill(self.rtree.root)

    def test_T3_4_overwrite_state(self):
        self.rtree.insert(Point(name="old", coordinates=[9.9, 9.9]))
        pts = self._get_points(3)
        self.rtree.bulk_load(pts)
        self.assertEqual(self.rtree.size(), 3)
        names = [p.name for p in self.rtree.all_points()]
        self.assertNotIn("old", names)

    # 4. Intersection Query
    def test_T4_1_end_to_end_intersection(self):
        pts = self._get_points(10)
        self.rtree.bulk_load(pts)
        query_poly = Polygon(name="query", coordinates=[[[4.5, 4.5], [6.5, 4.5], [6.5, 6.5], [4.5, 6.5]]])
        res = self.rtree.intersection_query(query_poly)
        res_names = {p.name for p in res}
        self.assertEqual(res_names, {"p5", "p6"})

    def test_T4_2_empty_intersection(self):
        pts = self._get_points(10)
        self.rtree.bulk_load(pts)
        query_poly = Polygon(name="query", coordinates=[[[100.0, 100.0], [101.0, 100.0], [101.0, 101.0], [100.0, 101.0]]])
        res = self.rtree.intersection_query(query_poly)
        self.assertEqual(len(res), 0)

    def test_T4_3_full_intersection(self):
        pts = self._get_points(10)
        self.rtree.bulk_load(pts)
        query_poly = Polygon(name="query", coordinates=[[[-1.0, -1.0], [20.0, -1.0], [20.0, 20.0], [-1.0, 20.0]]])
        res = self.rtree.intersection_query(query_poly)
        self.assertEqual(len(res), 10)

    def test_T4_4_pruning_validation(self):
        pts = self._get_points(50)
        self.rtree.bulk_load(pts)
        # A tiny query that should only hit a few nodes
        query_poly = Polygon(name="query", coordinates=[[[4.5, 4.5], [4.6, 4.5], [4.6, 4.6], [4.5, 4.6]]])
        
        # Monkeypatch _search_intersections to count visits
        original_search = self.rtree._search_intersections
        visits = 0
        def counting_search(node, query_mbr, matches):
            nonlocal visits
            visits += 1
            return original_search(node, query_mbr, matches)
            
        self.rtree._search_intersections = counting_search
        self.rtree.intersection_query(query_poly)
        self.rtree._search_intersections = original_search
        
        # Total nodes in tree of size 50 with cap 4 is ~15-20. We should visit much fewer.
        self.assertLess(visits, 20)

if __name__ == '__main__':
    unittest.main()
