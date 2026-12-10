import unittest
from retrieval import bm25, fuse, metrics

class RetrievalTests(unittest.TestCase):
    def test_exact_term(self):
        self.assertEqual(bm25("checkpoint", ["database", "checkpoint recovery"])[0][0], 1)
    def test_empty(self):
        self.assertEqual(bm25("query", []), [])
    def test_fusion(self):
        self.assertEqual(fuse([[1, 2], [2, 3]])[0], 2)
    def test_duplicate(self):
        self.assertEqual(fuse([[1, 1, 2], [2]])[0], 2)
    def test_metrics(self):
        self.assertEqual(metrics([[2, 1]], [{1}], 2), {"recall": 1.0, "mrr": 0.5})
    def test_invalid(self):
        with self.assertRaises(ValueError):
            metrics([], [])

if __name__ == "__main__":
    unittest.main()
