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
        leaf = self.rtree._choose_leaf(p_new)[-1]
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
        leaf = self.rtree._find_leaf(self.rtree.root, p1)[-1]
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

    def test_T3_5_single_element(self):
        # Bulk-loading one object must yield a proper leaf-rooted tree, not store
        # the raw object as the root.
        p = Point(name="only", coordinates=[1.0, 1.0])
        self.rtree.bulk_load([p])
        self.assertIsInstance(self.rtree.root, Node)
        self.assertTrue(self.rtree.root.is_leaf())
        self.assertEqual(self.rtree.size(), 1)
        self.assertIn(p, self.rtree.all_points())
        # the tree must still be queryable
        query_poly = Polygon(name="query", coordinates=[[[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]]])
        self.assertEqual({m.name for m in self.rtree.intersection_query(query_poly)}, {"only"})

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

    def _two_leaf_root(self, children):
        for leaf in children:
            leaf.update_mbr()
        root = Node(children=children)
        root.update_mbr()
        self.rtree.root = root
        return children

    def test_T5_1_choose_leaf_smallest_area_tiebreak(self):
        small = Node(children=[Point(name="s1", coordinates=[4.0, 4.0]),
                               Point(name="s2", coordinates=[6.0, 6.0])])
        large = Node(children=[Point(name="l1", coordinates=[0.0, 0.0]),
                               Point(name="l2", coordinates=[10.0, 10.0])])
        small, large = self._two_leaf_root([small, large])

        chosen_leaf = self.rtree._choose_leaf(Point(name="q", coordinates=[5.0, 5.0]))[-1]
        self.assertIs(chosen_leaf, small)

    def test_T5_2_choose_leaf_least_enlargement_not_intersection(self):
        big = Node(children=[Point(name="b1", coordinates=[0.0, 0.0]),
                             Point(name="b2", coordinates=[10.0, 10.0])])
        small = Node(children=[Point(name="m1", coordinates=[12.0, 12.0]),
                               Point(name="m2", coordinates=[13.0, 13.0])])
        big, small = self._two_leaf_root([big, small])

        poly = Polygon(name="q", coordinates=[[[9.0, 9.0], [11.0, 9.0], [11.0, 11.0], [9.0, 11.0]]])
        chosen_leaf = self.rtree._choose_leaf(poly)[-1]
        self.assertIs(chosen_leaf, small)

    def test_T5_3_insert_routes_to_tighter_leaf(self):
        small = Node(children=[Point(name="s1", coordinates=[4.0, 4.0]),
                               Point(name="s2", coordinates=[6.0, 6.0])])
        large = Node(children=[Point(name="l1", coordinates=[0.0, 0.0]),
                               Point(name="l2", coordinates=[10.0, 10.0])])
        small, large = self._two_leaf_root([small, large])

        p = Point(name="q", coordinates=[5.0, 5.0])
        self.rtree.insert(p)
        self.assertIn(p, small.children)
        self.assertNotIn(p, large.children)

    @staticmethod
    def _leaf_depths(node, depth=0, acc=None):
        """Collect the depth of every leaf node in the subtree."""
        acc = [] if acc is None else acc
        if node.is_leaf():
            acc.append(depth)
        else:
            for child in node.children:
                TestExercise1RTree._leaf_depths(child, depth + 1, acc)
        return acc

    def test_T6_1_condense_level_adjustment_after_root_split(self):
        def pt(name, x, y):
            return Point(name=name, coordinates=[float(x), float(y)])

        def nd(children):
            node = Node(children=list(children))
            node.update_mbr()
            return node

        def full_D(base_x, tag):
            return nd([nd([nd([pt(f"{tag}_{j}", base_x + j, j)])]) for j in range(6)])

        leaf = nd([pt("p_del", 0, 0), pt("lp1", 1, 1), pt("lp2", 2, 0)])
        b_s1 = nd([pt("bs1a", 0, 5), pt("bs1b", 1, 6)])
        b_s2 = nd([pt("bs2a", 2, 7), pt("bs2b", 0, 8)])
        B = nd([leaf, b_s1, b_s2])
        a_s1 = nd([nd([pt("as1a", 1002, 2), pt("as1b", 1003, 3)])])
        a_s2 = nd([nd([pt("as2a", 2002, 2), pt("as2b", 2003, 3)])])
        A = nd([B, a_s1, a_s2])
        root = nd([A, full_D(1000, "D2"), full_D(2000, "D3"), full_D(3000, "D4"),
                   full_D(4000, "D5"), full_D(5000, "D6")])

        tree = RTree(node_capacity=6)
        tree.root = root

        self.assertEqual(set(self._leaf_depths(tree.root)), {3})
        names_before = {p.name for p in tree.all_points()}

        tree.delete(leaf.children[0])

        self.assertEqual({p.name for p in tree.all_points()}, names_before - {"p_del"})
        self.assertEqual(len(set(self._leaf_depths(tree.root))), 1,
                         "leaves must stay on one level, level adjustment failed")

if __name__ == '__main__':
    unittest.main()
