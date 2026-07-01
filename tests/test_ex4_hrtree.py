import math
import unittest

import numpy as np

from backend.data.ndShapes import LineString, Point, Polygon
from backend.indices.spatiotemporal.hrtree import HRNode, HRTree, HRTreeIndex


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def make_point(name, x, y, insertion_time=0, deletion_time=None, extend=0.0):
    return Point(
        name=name,
        coordinates=[float(x), float(y)],
        extend=extend,
        insertion_time=insertion_time,
        deletion_time=deletion_time,
    )


def diagonal_points(n, insertion_time=0, deletion_time=None):
    """n points on the diagonal: p0=(0,0), p1=(1,1), ..."""
    return [make_point(f"p{i}", i, i, insertion_time, deletion_time) for i in range(n)]


def grid_points(n, insertion_time=0, deletion_time=None, cols=7):
    """n points laid out on a grid, useful for dense fan-out / split tests."""
    return [
        make_point(f"p{i}", i % cols, i // cols, insertion_time, deletion_time)
        for i in range(n)
    ]


def temporal_points(specs, cols=7):
    """
    Build a temporal dataset with globally unique names.

    ``specs`` is a list of ``(count, insertion_time, deletion_time)`` tuples;
    points are numbered p0..p(N-1) across the whole dataset so names never
    collide between timesteps.
    """
    points = []
    index = 0
    for count, insertion_time, deletion_time in specs:
        for _ in range(count):
            points.append(
                make_point(f"p{index}", index % cols, index // cols, insertion_time, deletion_time)
            )
            index += 1
    return points


def box(xmin, ymin, xmax, ymax, name="q"):
    """An axis-aligned rectangular query polygon."""
    return Polygon(name, [[[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]])


# --------------------------------------------------------------------------- #
# Invariant helpers
# --------------------------------------------------------------------------- #
def leaves(tree):
    return [node for node in tree.all_nodes() if node.is_leaf()]


def mbr_encloses(outer, inner, eps=1e-9):
    return bool(
        np.all(outer.min_coordinates <= inner.min_coordinates + eps)
        and np.all(outer.max_coordinates + eps >= inner.max_coordinates)
    )


class HRTreeAssertions(unittest.TestCase):
    """Reusable assertions shared by the HRTree and HRTreeIndex test cases."""

    def assert_valid_tree(self, tree, capacity):
        """Assert the structural R-tree invariants for a single version."""
        root = tree.root

        # An empty tree has a childless root and no MBR.
        if not root.children:
            self.assertIsNone(root.mbr)
            return

        for node in tree.all_nodes():
            # 1. Fan-out never exceeds the configured capacity.
            self.assertLessEqual(len(node.children), capacity, "node exceeds capacity")

            if node.children:
                self.assertIsNotNone(node.mbr, "a non-empty node must have an MBR")

            if node.is_leaf():
                for child in node.children:
                    self.assertNotIsInstance(child, HRNode, "leaf must hold spatial objects")
                    # 2. The leaf MBR encloses every object it stores.
                    self.assertTrue(
                        mbr_encloses(node.mbr, child.mbr),
                        "leaf MBR must enclose its points",
                    )
            else:
                for child in node.children:
                    self.assertIsInstance(child, HRNode, "internal node holds HRNodes")
                    if child.mbr is not None:
                        # 3. A parent MBR encloses each child's MBR.
                        self.assertTrue(
                            mbr_encloses(node.mbr, child.mbr),
                            "internal MBR must enclose child MBRs",
                        )

        # 5. A correct R-tree is height-balanced: every leaf at the same depth.
        self.assert_balanced(tree)

    def assert_balanced(self, tree):
        depths = set()

        def walk(node, depth):
            if node.is_leaf():
                depths.add(depth)
                return
            for child in node.children:
                if isinstance(child, HRNode):
                    walk(child, depth + 1)

        if tree.root.children:
            walk(tree.root, 0)
        self.assertLessEqual(
            len(depths), 1, f"tree is not height-balanced; leaf depths={sorted(depths)}"
        )

    def assert_points(self, tree, expected_names):
        got = sorted(p.name for p in tree.all_points())
        self.assertEqual(got, sorted(expected_names))


# --------------------------------------------------------------------------- #
# HRTree - per-version R-tree
# --------------------------------------------------------------------------- #
class TestHRTreeCore(HRTreeAssertions):
    CAP = 4

    def new_tree(self):
        return HRTree(node_capacity=self.CAP, current_timestep=0)

    # --- empty tree -------------------------------------------------------- #
    def test_T1_1_empty_tree(self):
        t = self.new_tree()
        self.assertEqual(t.size(), 0)
        self.assertEqual(t.all_points(), [])
        self.assertIsNone(t.nearest_neighbor_query(make_point("q", 0, 0)))
        self.assertEqual(t.intersection_query(make_point("q", 0, 0, extend=1.0)), [])
        self.assert_valid_tree(t, self.CAP)

    # --- bulk load --------------------------------------------------------- #
    def test_T2_1_bulk_load_small_single_leaf(self):
        t = self.new_tree()
        t.bulk_load(diagonal_points(3))
        self.assertTrue(t.root.is_leaf())
        self.assertEqual(t.size(), 3)
        self.assert_valid_tree(t, self.CAP)

    def test_T2_2_bulk_load_large_all_present(self):
        pts = grid_points(50)
        t = self.new_tree()
        t.bulk_load(list(pts))
        self.assertEqual(t.size(), 50)
        self.assert_points(t, [p.name for p in pts])
        self.assert_valid_tree(t, self.CAP)

    def test_T2_3_bulk_load_builds_multilevel_tree(self):
        t = self.new_tree()
        t.bulk_load(grid_points(50))
        self.assertFalse(t.root.is_leaf())
        self.assertIsInstance(t.root.children[0], HRNode)

    def test_T2_4_bulk_load_overwrites_state(self):
        t = self.new_tree()
        t.insert(make_point("old", 9, 9))
        t.bulk_load(diagonal_points(3))
        self.assert_points(t, ["p0", "p1", "p2"])

    def test_T2_5_bulk_load_empty(self):
        t = self.new_tree()
        t.bulk_load([])
        self.assertEqual(t.size(), 0)
        self.assert_valid_tree(t, self.CAP)

    def test_T2_6_bulk_load_single_element(self):
        # Bulk-loading one object must yield a proper leaf-rooted tree, not store
        # the raw object as the root.
        t = self.new_tree()
        t.bulk_load([make_point("only", 1, 1)])
        self.assertIsInstance(t.root, HRNode)
        self.assertTrue(t.root.is_leaf())
        self.assertEqual(t.size(), 1)
        self.assert_points(t, ["only"])
        self.assert_valid_tree(t, self.CAP)

    # --- insert ------------------------------------------------------------ #
    def test_T3_1_insert_into_empty(self):
        t = self.new_tree()
        p = make_point("p", 1, 1)
        t.insert(p)
        self.assertIn(p, t.root.children)
        self.assertEqual(t.size(), 1)

    def test_T3_2_insert_root_split(self):
        t = self.new_tree()
        for p in diagonal_points(5):
            t.insert(p)
        self.assertFalse(t.root.is_leaf())
        self.assertEqual(t.size(), 5)
        self.assert_valid_tree(t, self.CAP)

    def test_T3_3_insert_many_with_cascading_splits(self):
        t = self.new_tree()
        pts = grid_points(60)
        for p in pts:
            t.insert(p)
        self.assertEqual(t.size(), 60)
        self.assert_points(t, [p.name for p in pts])
        self.assert_valid_tree(t, self.CAP)

    def test_T3_4_insert_keeps_capacity_invariant(self):
        t = self.new_tree()
        for p in grid_points(40):
            t.insert(p)
        for node in t.all_nodes():
            self.assertLessEqual(len(node.children), self.CAP)

    def test_T3_5_choose_leaf_uses_proximity(self):
        # Two well-separated clusters force two leaves; the chosen leaf must be
        # the near cluster, never the far one.
        near = [make_point("a", 0, 0), make_point("b", 0, 1),
                make_point("c", 1, 0), make_point("d", 1, 1)]
        far = [make_point("e", 20, 20), make_point("f", 20, 21),
               make_point("g", 21, 20), make_point("h", 21, 21)]
        t = self.new_tree()
        t.bulk_load(near + far)
        self.assertFalse(t.root.is_leaf())
        leaf = t._choose_leaf(make_point("query", 0.5, 0.5))[-1]
        names = {c.name for c in leaf.children}
        self.assertTrue(names & {"a", "b", "c", "d"})
        self.assertEqual(names & {"e", "f", "g", "h"}, set())

    # --- delete ------------------------------------------------------------ #
    def test_T4_1_delete_existing(self):
        pts = diagonal_points(4)
        t = self.new_tree()
        t.bulk_load(list(pts))
        t.delete(pts[0])
        self.assertEqual(t.size(), 3)
        self.assertNotIn(pts[0], t.all_points())

    def test_T4_2_delete_missing_is_noop(self):
        pts = diagonal_points(3)
        t = self.new_tree()
        t.bulk_load(list(pts))
        try:
            t.delete(make_point("ghost", 99, 99))
        except Exception as exc:  # noqa: BLE001
            self.fail(f"deleting a missing point raised: {exc}")
        self.assertEqual(t.size(), 3)

    def test_T4_3_delete_with_condense_preserves_points(self):
        pts = grid_points(20)
        t = self.new_tree()
        t.bulk_load(list(pts))
        t.delete(pts[0])
        self.assertEqual(t.size(), 19)
        self.assert_points(t, [p.name for p in pts[1:]])
        self.assert_valid_tree(t, self.CAP)

    def test_T4_4_delete_many_keeps_tree_valid(self):
        pts = grid_points(30)
        t = self.new_tree()
        t.bulk_load(list(pts))
        for p in pts[:10]:
            t.delete(p)
        self.assertEqual(t.size(), 20)
        self.assert_points(t, [p.name for p in pts[10:]])
        self.assert_valid_tree(t, self.CAP)

    def test_T4_5_delete_collapses_height(self):
        pts = diagonal_points(8)
        t = self.new_tree()
        t.bulk_load(list(pts))
        self.assertFalse(t.root.is_leaf())  # 8 > capacity -> multi-level
        for p in pts[:4]:
            t.delete(p)
        self.assertEqual(t.size(), 4)
        self.assertTrue(t.root.is_leaf(), "condensing back down to capacity collapses the root")
        self.assert_points(t, [p.name for p in pts[4:]])
        self.assert_valid_tree(t, self.CAP)

    def test_T4_6_condense_level_adjustment_after_root_split(self):
        # Static construction (capacity 6) where deleting one point cascades a
        # CondenseTree that eliminates two internal nodes. Re-inserting the
        # shallower (level-1) orphans splits the root *mid-condense*, growing the
        # tree by one level; the deeper (level-2) orphans queued behind must then
        # be re-inserted one level deeper than their original tag. Two things in
        # _choose_leaf / _condense_tree make this work: incrementing current_level
        # while descending (so level targeting works at all), and the
        # `level_increase` compensation after the root split. Drop either and this
        # delete leaves the tree structurally broken or unbalanced.
        cap = 6

        def nd(children):
            node = HRNode(children=list(children), insertion_time=0)
            node.update_mbr()
            return node

        def full_D(base_x, tag):
            # full depth-1 node (6 children); 2D spread so MBR areas are nonzero
            # and least-enlargement routing is spatial. Leaves sit at depth 3.
            return nd([nd([nd([make_point(f"{tag}_{j}", base_x + j, j)])]) for j in range(6)])

        # Delete path R -> A -> B -> leaf, all near the origin cluster.
        leaf = nd([make_point("p_del", 0, 0), make_point("lp1", 1, 1), make_point("lp2", 2, 0)])
        b_s1 = nd([make_point("bs1a", 0, 5), make_point("bs1b", 1, 6)])
        b_s2 = nd([make_point("bs2a", 2, 7), make_point("bs2b", 0, 8)])
        B = nd([leaf, b_s1, b_s2])
        # A's other children sit inside D2's / D3's boxes so that, once orphaned,
        # they route into those (full) nodes and force splits that reach the root.
        a_s1 = nd([nd([make_point("as1a", 1002, 2), make_point("as1b", 1003, 3)])])  # D2 region
        a_s2 = nd([nd([make_point("as2a", 2002, 2), make_point("as2b", 2003, 3)])])  # D3 region
        A = nd([B, a_s1, a_s2])
        root = nd([A, full_D(1000, "D2"), full_D(2000, "D3"), full_D(3000, "D4"),
                   full_D(4000, "D5"), full_D(5000, "D6")])

        t = HRTree(node_capacity=cap, current_timestep=0)
        t.root = root
        names_before = {p.name for p in t.all_points()}
        self.assert_valid_tree(t, cap)  # balanced & structurally sound to begin with

        t.delete(leaf.children[0])  # delete p_del -> triggers the cascade

        self.assert_points(t, names_before - {"p_del"})
        # The mid-condense root split takes the tree to height 4; re-inserted
        # orphans must all land on that one leaf level, with no HRNode stranded
        # inside a leaf and no point stranded inside an internal node.
        self.assert_valid_tree(t, cap)

    # --- intersection query ------------------------------------------------ #
    def test_T5_1_intersection_partial(self):
        t = self.new_tree()
        t.bulk_load(diagonal_points(10))
        q = Polygon("q", [[[4.5, 4.5], [6.5, 4.5], [6.5, 6.5], [4.5, 6.5]]])
        names = {p.name for p in t.intersection_query(q)}
        self.assertEqual(names, {"p5", "p6"})

    def test_T5_2_intersection_empty(self):
        t = self.new_tree()
        t.bulk_load(diagonal_points(10))
        q = Polygon("q", [[[100, 100], [101, 100], [101, 101], [100, 101]]])
        self.assertEqual(t.intersection_query(q), [])

    def test_T5_3_intersection_full(self):
        t = self.new_tree()
        t.bulk_load(diagonal_points(10))
        q = Polygon("q", [[[-1, -1], [20, -1], [20, 20], [-1, 20]]])
        self.assertEqual(len(t.intersection_query(q)), 10)

    def test_T5_4_intersection_with_buffered_points(self):
        # extended points have real area; a query touching only one buffer hits one.
        pts = [make_point("a", 0, 0, extend=0.5), make_point("b", 5, 5, extend=0.5)]
        t = self.new_tree()
        t.bulk_load(list(pts))
        q = make_point("q", 0.3, 0.3, extend=0.3)
        names = {p.name for p in t.intersection_query(q)}
        self.assertIn("a", names)
        self.assertNotIn("b", names)

    def test_T5_5_intersection_refines_mbr_false_positive(self):
        # A lower-left triangle whose MBR is the whole 10x10 box but whose area
        # excludes the upper-right corner. A query square in that corner overlaps
        # the triangle's MBR yet not the triangle itself: the refine step must
        # discard the MBR-level false positive.
        triangle = Polygon("tri", [[[0, 0], [10, 0], [0, 10]]])
        decoy = Polygon("decoy", [[[50, 50], [51, 50], [50, 51]]])  # far away
        t = self.new_tree()
        t.bulk_load([triangle, decoy])
        corner = box(8, 8, 9, 9, name="corner")
        self.assertTrue(triangle.mbr.intersects(corner.mbr))  # MBRs overlap ...
        self.assertEqual(t.intersection_query(corner), [])     # ... geometries do not
        # a query that genuinely overlaps the triangle still hits.
        overlap = Polygon("overlap", [[[0, 0], [1, 0], [0, 1]]])
        self.assertEqual({p.name for p in t.intersection_query(overlap)}, {"tri"})

    def test_T5_6_intersection_with_linestring_query(self):
        t = self.new_tree()
        t.bulk_load(diagonal_points(10))
        # the segment (2,2)->(5,5) runs exactly through p2..p5 on the diagonal.
        line = LineString("path", [[2, 2], [5, 5]])
        names = {p.name for p in t.intersection_query(line)}
        self.assertEqual(names, {"p2", "p3", "p4", "p5"})

    def test_T5_7_intersection_matches_bruteforce(self):
        rng = np.random.default_rng(7)
        coords = rng.integers(0, 20, size=(60, 2))
        pts = [make_point(f"p{i}", int(x), int(y)) for i, (x, y) in enumerate(coords)]
        t = self.new_tree()
        t.bulk_load(list(pts))
        queries = [
            box(2, 2, 8, 8),
            box(0, 0, 19, 19),
            box(10, 10, 12, 12),
            box(-5, -5, 0, 0),
            box(15, 0, 19, 5),
        ]
        for q in queries:
            expected = {p.name for p in pts if p.intersects(q)}
            actual = {p.name for p in t.intersection_query(q)}
            self.assertEqual(actual, expected, f"mismatch for {q.coordinates.tolist()}")

    def test_T5_8_intersection_returns_all_duplicates(self):
        pts = [make_point(f"dup{i}", 3, 3) for i in range(5)]
        pts += [make_point("far0", 10, 10), make_point("far1", 15, 15), make_point("far2", 0, 0)]
        t = self.new_tree()
        t.bulk_load(list(pts))
        q = box(2.5, 2.5, 3.5, 3.5)
        names = sorted(p.name for p in t.intersection_query(q))
        self.assertEqual(names, sorted(f"dup{i}" for i in range(5)))

    # --- nearest neighbour ------------------------------------------------- #
    def test_T6_1_nearest_neighbor_exact_hit(self):
        t = self.new_tree()
        t.bulk_load(diagonal_points(10))
        nn = t.nearest_neighbor_query(make_point("q", 3, 3))
        self.assertEqual(nn.name, "p3")

    def test_T6_2_nearest_neighbor_offset_matches_bruteforce(self):
        pts = diagonal_points(10)
        t = self.new_tree()
        t.bulk_load(list(pts))
        q = make_point("q", 6.4, 6.4)
        nn = t.nearest_neighbor_query(q)
        dists = [(p.mbr.minimum_distance_to(q), p.name) for p in pts]
        best = min(d for d, _ in dists)
        argmin = {n for d, n in dists if math.isclose(d, best)}
        self.assertIn(nn.name, argmin)

    def test_T6_3_nearest_neighbor_empty(self):
        self.assertIsNone(self.new_tree().nearest_neighbor_query(make_point("q", 0, 0)))

    def test_T6_4_nearest_neighbor_far_query(self):
        t = self.new_tree()
        t.bulk_load(diagonal_points(10))
        nn = t.nearest_neighbor_query(make_point("q", 100, 100))
        self.assertEqual(nn.name, "p9")  # (9,9) is the closest to (100,100)

    def test_T6_5_nearest_neighbor_tie_returns_a_closest(self):
        pts = [make_point("left", 0, 0), make_point("right", 4, 0)]
        t = self.new_tree()
        t.bulk_load(list(pts))
        q = make_point("q", 2, 0)  # equidistant from both
        nn = t.nearest_neighbor_query(q)
        self.assertIn(nn.name, {"left", "right"})
        best = min(p.mbr.minimum_distance_to(q) for p in pts)
        self.assertAlmostEqual(nn.mbr.minimum_distance_to(q), best)

    def test_T6_6_nearest_neighbor_matches_bruteforce(self):
        rng = np.random.default_rng(11)
        coords = rng.integers(0, 30, size=(50, 2))
        pts = [make_point(f"p{i}", int(x), int(y)) for i, (x, y) in enumerate(coords)]
        t = self.new_tree()
        t.bulk_load(list(pts))
        for qx in range(0, 30, 6):
            for qy in range(0, 30, 6):
                q = make_point("q", qx + 0.5, qy + 0.5)
                nn = t.nearest_neighbor_query(q)
                dists = [(p.mbr.minimum_distance_to(q), p.name) for p in pts]
                best = min(d for d, _ in dists)
                argmin = {n for d, n in dists if math.isclose(d, best)}
                self.assertIn(nn.name, argmin, f"wrong NN at ({qx},{qy})")

    def test_T6_7_nearest_neighbor_uses_mbr_distance_not_centroid(self):
        # 'big' has a large buffer reaching toward the query; 'small' is a plain
        # point. Their centroids are equidistant, but by MBR distance 'big' wins.
        big = make_point("big", 0, 0, extend=2.0)  # MBR (-2,-2)..(2,2)
        small = make_point("small", 5, 0)
        t = self.new_tree()
        t.bulk_load([big, small])
        q = make_point("q", 2.5, 0)
        self.assertAlmostEqual(big.mbr.minimum_distance_to(q), 0.5)
        self.assertAlmostEqual(small.mbr.minimum_distance_to(q), 2.5)
        self.assertEqual(t.nearest_neighbor_query(q).name, "big")

# --------------------------------------------------------------------------- #
# HRTreeIndex - historical / temporal index
# --------------------------------------------------------------------------- #
class TestHRTreeIndex(HRTreeAssertions):
    CAP = 4

    def new_index(self):
        return HRTreeIndex(node_capacity=self.CAP)

    @staticmethod
    def alive_names(points, t):
        """Names of points alive at timestamp ``t``: inserted <= t and not yet deleted."""
        return {
            p.name
            for p in points
            if p.insertion_time <= t and (p.deletion_time is None or p.deletion_time > t)
        }

    # --- construction ------------------------------------------------------ #
    def test_I1_1_empty_input(self):
        idx = self.new_index()
        idx.bulk_load([])
        self.assertEqual(idx.trees, {})

    def test_I1_2_single_timestamp(self):
        idx = self.new_index()
        pts = grid_points(12)
        idx.bulk_load(list(pts))
        self.assertEqual(list(idx.trees.keys()), [0])
        self.assert_points(idx.trees[0], [p.name for p in pts])
        self.assert_valid_tree(idx.trees[0], self.CAP)

    def test_I1_3_timestamps_are_union_of_insert_and_delete(self):
        pts = temporal_points([(6, 0, None), (4, 2, None), (2, 0, 3)])
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertEqual(sorted(idx.trees.keys()), [0, 2, 3])

    # --- temporal membership ---------------------------------------------- #
    def test_I2_1_version_membership_correct(self):
        pts = temporal_points([(10, 0, None), (5, 1, None), (3, 0, 2), (4, 2, None)])
        idx = self.new_index()
        idx.bulk_load(pts)
        for t in idx.trees:
            self.assert_points(idx.trees[t], self.alive_names(pts, t))

    def test_I2_2_insertions_accumulate(self):
        pts = temporal_points([(8, 0, None), (8, 1, None), (8, 2, None)])
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertEqual(idx.trees[0].size(), 8)
        self.assertEqual(idx.trees[1].size(), 16)
        self.assertEqual(idx.trees[2].size(), 24)

    def test_I2_3_deletions_remove(self):
        pts = temporal_points([(15, 0, None), (5, 0, 1)])
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertEqual(idx.trees[0].size(), 20)
        self.assertEqual(idx.trees[1].size(), 15)
        self.assert_points(idx.trees[1], self.alive_names(pts, 1))

    def test_I2_4_insert_and_delete_same_timestep(self):
        # a point inserted and deleted at the same (non-first) timestep is absent
        pts = temporal_points([(6, 0, None), (1, 1, 1)])
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertNotIn("p6", [p.name for p in idx.trees[1].all_points()])
        self.assertEqual(idx.trees[1].size(), 6)

    def test_I2_5_mixed_inserts_and_deletes_over_three_steps(self):
        # 30 points live from t0 and 5 more (inserted at t0) deleted at t2,
        # plus 10 inserted at t1.  t0: 35 alive, t1: 45 alive, t2: 40 alive.
        pts = temporal_points([(30, 0, None), (10, 1, None), (5, 0, 2)])
        idx = self.new_index()
        idx.bulk_load(pts)
        self.assertEqual(idx.trees[0].size(), 35)
        self.assertEqual(idx.trees[1].size(), 45)
        self.assertEqual(idx.trees[2].size(), 40)
        for t in idx.trees:
            self.assert_points(idx.trees[t], self.alive_names(pts, t))

    # --- per-version validity --------------------------------------------- #
    def test_I3_1_every_version_is_valid(self):
        pts = temporal_points([(25, 0, None), (10, 1, None), (6, 0, 2), (8, 2, None)])
        idx = self.new_index()
        idx.bulk_load(pts)
        for t in idx.trees:
            self.assert_valid_tree(idx.trees[t], self.CAP)

    def test_I3_2_capacity_respected_in_all_versions(self):
        pts = temporal_points([(20, 0, None), (20, 1, None)])
        idx = self.new_index()
        idx.bulk_load(pts)
        for tree in idx.trees.values():
            for node in tree.all_nodes():
                self.assertLessEqual(len(node.children), self.CAP)

    # --- structural version sharing --------------------------------------- #
    def test_I4_1_unchanged_leaves_shared_by_identity(self):
        pts = temporal_points([(30, 0, None), (1, 1, None)])
        idx = self.new_index()
        idx.bulk_load(pts)
        prev_leaf_ids = {id(n) for n in leaves(idx.trees[0])}
        cur_leaf_ids = {id(n) for n in leaves(idx.trees[1])}
        shared = prev_leaf_ids & cur_leaf_ids
        self.assertGreater(len(shared), 0, "versions must share unchanged leaves")
        # only the touched leaf path is rebuilt; everything else is reused
        self.assertLessEqual(len(prev_leaf_ids - cur_leaf_ids), 2)
        self.assertGreaterEqual(len(shared), len(prev_leaf_ids) - 2)

    def test_I4_2_one_leaf_differs_on_localized_insert(self):
        pts = [make_point(f"p{i}", i, i, insertion_time=0) for i in range(9)]
        pts.append(make_point("p9", 9, 9, insertion_time=1))
        idx = self.new_index()
        idx.bulk_load(pts)
        first = {hash(n) for n in leaves(idx.trees[0])}
        second = {hash(n) for n in leaves(idx.trees[1])}
        self.assertEqual(len(first - second), 1)

    def test_I4_3_versions_are_distinct_trees_sharing_data(self):
        pts = temporal_points([(12, 0, None), (4, 1, None)])
        idx = self.new_index()
        idx.bulk_load(pts)
        t0, t1 = idx.trees[0], idx.trees[1]
        self.assertIsNot(t0, t1)
        self.assertIsNot(t0.root, t1.root)
        shared_names = self.alive_names(pts, 0)
        objs0 = {p.name: id(p) for p in t0.all_points() if p.name in shared_names}
        objs1 = {p.name: id(p) for p in t1.all_points() if p.name in shared_names}
        self.assertEqual(objs0, objs1)

    # --- queries on a chosen version -------------------------------------- #
    def test_I5_1_intersection_query_per_version(self):
        pts = [make_point(f"p{i}", i, i, insertion_time=0) for i in range(10)]
        pts.append(make_point("p10", 5, 5, insertion_time=1))
        idx = self.new_index()
        idx.bulk_load(pts)
        q = Polygon("q", [[[4.5, 4.5], [5.5, 4.5], [5.5, 5.5], [4.5, 5.5]]])
        names0 = {p.name for p in idx.trees[0].intersection_query(q)}
        names1 = {p.name for p in idx.trees[1].intersection_query(q)}
        self.assertEqual(names0, {"p5"})
        self.assertEqual(names1, {"p5", "p10"})

    def test_I5_2_nearest_neighbor_per_version(self):
        pts = [make_point(f"p{i}", i, i, insertion_time=0) for i in range(10)]
        idx = self.new_index()
        idx.bulk_load(pts)
        nn = idx.trees[0].nearest_neighbor_query(make_point("q", 7, 7))
        self.assertEqual(nn.name, "p7")

    def test_I5_3_intersection_reflects_deletions(self):
        # 'target' sits inside the query box at t0 and is deleted at t1.
        pts = [make_point(f"p{i}", i, i, insertion_time=0) for i in range(8)]
        pts.append(make_point("target", 3, 3, insertion_time=0, deletion_time=1))
        idx = self.new_index()
        idx.bulk_load(pts)
        q = box(2.6, 2.6, 3.4, 3.4)  # contains only (3,3): p3 and target
        names0 = {p.name for p in idx.trees[0].intersection_query(q)}
        names1 = {p.name for p in idx.trees[1].intersection_query(q)}
        self.assertEqual(names0, {"p3", "target"})
        self.assertEqual(names1, {"p3"})

    def test_I5_4_intersection_matches_bruteforce_per_version(self):
        pts = temporal_points([(20, 0, None), (10, 1, None), (8, 0, 2)])
        idx = self.new_index()
        idx.bulk_load(pts)
        queries = [box(0, 0, 3, 3), box(1, 1, 5, 2), box(2, 0, 6, 6)]
        for t in idx.trees:
            alive_pts = [p for p in pts if p.name in self.alive_names(pts, t)]
            for q in queries:
                expected = {p.name for p in alive_pts if p.intersects(q)}
                actual = {p.name for p in idx.trees[t].intersection_query(q)}
                self.assertEqual(actual, expected, f"version {t} query mismatch")

    def test_I5_5_nearest_neighbor_reflects_inserts(self):
        # a strictly closer point is inserted at t1 and must take over the NN.
        pts = [make_point(f"p{i}", i * 10, 0, insertion_time=0) for i in range(5)]
        pts.append(make_point("closer", 3, 0, insertion_time=1))
        idx = self.new_index()
        idx.bulk_load(pts)
        q = make_point("q", 2, 0)
        self.assertEqual(idx.trees[0].nearest_neighbor_query(q).name, "p0")
        self.assertEqual(idx.trees[1].nearest_neighbor_query(q).name, "closer")

    def test_I5_6_nearest_neighbor_matches_bruteforce_per_version(self):
        pts = temporal_points([(20, 0, None), (10, 1, None), (6, 0, 2)])
        idx = self.new_index()
        idx.bulk_load(pts)
        for t in idx.trees:
            alive_pts = [p for p in pts if p.name in self.alive_names(pts, t)]
            for qx in range(8):
                q = make_point("q", qx + 0.3, 1.3)
                nn = idx.trees[t].nearest_neighbor_query(q)
                dists = [(p.mbr.minimum_distance_to(q), p.name) for p in alive_pts]
                best = min(d for d, _ in dists)
                argmin = {n for d, n in dists if math.isclose(d, best)}
                self.assertIn(nn.name, argmin, f"wrong NN in version {t} at x={qx}")


if __name__ == "__main__":
    unittest.main()
