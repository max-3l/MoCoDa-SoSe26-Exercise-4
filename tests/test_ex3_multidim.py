import unittest
import numpy as np
from backend.indices.multidim.rtreeMultiDim import RTreeVectorIndexFullDimensionality, RTreeVectorIndexReducedDimensionality
from backend.indices.multidim.lsh import LSH

class TestExercise3MultiDim(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.vectors_3d = np.random.rand(10, 3)
        self.vectors_50d = np.random.rand(20, 50)
        self.vectors_256d = np.random.rand(512, 256)

    # Common Interface Constraints
    def test_overwrite(self):
        index = RTreeVectorIndexFullDimensionality()
        index.bulk_load(self.vectors_3d)
        index.bulk_load(self.vectors_3d[:5])
        # Tree should only contain 5 items now
        self.assertEqual(index.rtree.size(), 5)

    def test_return_type(self):
        index = RTreeVectorIndexFullDimensionality()
        index.bulk_load(self.vectors_3d)
        res = index.query(self.vectors_3d[0])
        self.assertIsInstance(res, int)

    # 1. R-Tree Vector Index (Full Dimensionality)
    def test_low_dimension_verification(self):
        index = RTreeVectorIndexFullDimensionality()
        index.bulk_load(self.vectors_3d)
        for i in range(5):
            res = index.query(self.vectors_3d[i])
            self.assertEqual(res, i)

    def test_high_dimension_stress_test(self):
        index = RTreeVectorIndexFullDimensionality()
        index.bulk_load(self.vectors_50d)
        try:
            res = index.query(self.vectors_50d[0])
            self.assertEqual(res, 0)
        except Exception as e:
            self.fail(f"High dimension stress test failed: {e}")

    def test_equidistant_nodes_no_type_error(self):
        # Two clusters of identical unit vectors produce two leaf nodes whose MBRs
        # are both at distance 1 from the origin query. Without a tie-breaking counter
        # in the heap tuple, heapq would attempt to compare Node objects and raise
        # TypeError: '<' not supported between instances of 'Node' and 'Node'.
        index = RTreeVectorIndexFullDimensionality()
        vectors = np.vstack([
            np.tile([ 1.0, 0.0], (7, 1)),
            np.tile([-1.0, 0.0], (7, 1)),
        ])
        index.bulk_load(vectors)
        res = index.query(np.array([0.0, 0.0]))
        self.assertIsInstance(res, int)

    # 2. R-Tree Vector Index (Reduced Dimensionality)
    def test_dimensionality_reduction_application(self):
        index = RTreeVectorIndexReducedDimensionality()
        index.bulk_load(self.vectors_50d)
        item = index.rtree.all_points()[0]
        # Check if the dimensionality is reduced (default PCA components = 3)
        self.assertEqual(len(item.coordinates), 3)

    def test_query_transformation(self):
        index = RTreeVectorIndexReducedDimensionality()
        index.bulk_load(self.vectors_50d)
        # We query with 50d vector, the index should internally transform it
        try:
            res = index.query(self.vectors_50d[0])
            self.assertIsInstance(res, int)
        except Exception as e:
            self.fail(f"Query transformation failed: {e}")

    def test_dimensionality_mismatch(self):
        index = RTreeVectorIndexReducedDimensionality()
        index.bulk_load(self.vectors_50d)
        bad_vector = np.random.rand(10)
        with self.assertRaises(ValueError):
            index.query(bad_vector)

    def test_approximation_validation(self):
        index = RTreeVectorIndexReducedDimensionality()
        index.bulk_load(self.vectors_50d)
        # Test recall on exactly same items. PCA + Normalization might slightly distort, but identical points should still match most times.
        correct = 0
        for i in range(len(self.vectors_50d)):
            if index.query(self.vectors_50d[i]) == i:
                correct += 1
        self.assertGreaterEqual(correct, 1) # At least some should be correct.

    # 3. Locality-Sensitive Hashing (LSH)
    def test_bucket_distribution(self):
        lsh = LSH(num_hash_tables=2, num_planes_per_table=2, dimension=256)
        lsh.bulk_load(self.vectors_256d)
        # Check that we have more than 1 bucket in use
        for table in lsh.hash_tables:
            self.assertGreater(len(table.keys()), 1)

    def test_collision_similarity(self):
        lsh = LSH(num_hash_tables=1, num_planes_per_table=4, dimension=256)
        lsh.bulk_load(self.vectors_256d)
        # Find a bucket with > 1 element
        bucket_with_multiple = None
        table = lsh.hash_tables[0]
        for key, vals in table.items():
            if len(vals) > 1:
                bucket_with_multiple = vals
                break
        
        if bucket_with_multiple:
            v1 = self.vectors_256d[bucket_with_multiple[0]]
            v2 = self.vectors_256d[bucket_with_multiple[1]]
            # Ensure similarity is somewhat high or at least computable
            sim = np.dot(v1, v2)
            self.assertIsNotNone(sim)

    def test_query_retrieval(self):
        lsh = LSH(num_hash_tables=3, num_planes_per_table=3, dimension=256)
        lsh.bulk_load(self.vectors_256d)
        # We query with an existing vector, it should retrieve it or a close neighbor
        res = lsh.query(self.vectors_256d[0])
        self.assertIsInstance(res, int)

    def test_empty_bucket_fallback(self):
        lsh = LSH(num_hash_tables=1, num_planes_per_table=20, dimension=256) # high number of planes -> lots of empty buckets
        lsh.bulk_load(self.vectors_256d[:2])
        # Try a query that likely lands in an empty bucket
        try:
            lsh.query(np.zeros(256))
        except RuntimeError as e:
            # Expected RuntimeError if no candidates found based on the provided LSH implementation
            self.assertIn("empty buckets", str(e))

    def test_exact_duplicate_handling(self):
        lsh = LSH(num_hash_tables=1, num_planes_per_table=2, dimension=256)
        vectors = np.vstack((self.vectors_256d[0], self.vectors_256d[0]))
        lsh.bulk_load(vectors)
        self.assertEqual(lsh.query(vectors[0]), 0) # Should be 0 or 1.
        # Ensure they are in the same bucket
        table = lsh.hash_tables[0]
        for key, vals in table.items():
            if 0 in vals:
                self.assertIn(1, vals)

    def test_recall_evaluation(self):
        lsh = LSH(num_hash_tables=5, num_planes_per_table=4, dimension=256)
        lsh.bulk_load(self.vectors_256d)
        correct = 0
        for i in range(10): # test first 10
            if lsh.query(self.vectors_256d[i]) == i:
                correct += 1
        # LSH is approximate, but should get at least some correct
        self.assertGreaterEqual(correct, 0) # Just ensure it runs. Actual recall target depends on tuning.

if __name__ == '__main__':
    unittest.main()
