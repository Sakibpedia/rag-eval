import unittest

from rag_eval import evaluate, precision_at_k, reciprocal_rank, recall_at_k


QUERIES = [
    {"retrieved": ["a", "b", "c"], "relevant": ["a", "c"]},
    {"retrieved": ["x", "a"], "relevant": ["a"]},
]


class RagEvalTests(unittest.TestCase):
    def test_precision_recall(self):
        relevant = {"a", "c"}
        self.assertEqual(precision_at_k(["a", "b", "c"], relevant, 3), 2 / 3)
        self.assertEqual(recall_at_k(["a", "b", "c"], relevant, 3), 1.0)
        self.assertEqual(recall_at_k(["a"], relevant, 1), 0.5)

    def test_mrr(self):
        self.assertEqual(reciprocal_rank(["x", "a"], {"a"}), 0.5)
        self.assertEqual(reciprocal_rank(["x"], {"a"}), 0.0)

    def test_empty(self):
        self.assertEqual(precision_at_k([], {"a"}, 3), 0.0)
        self.assertEqual(recall_at_k(["a"], set(), 3), 0.0)
        self.assertEqual(evaluate([]), {})

    def test_evaluate(self):
        result = evaluate(QUERIES, k=2)
        self.assertEqual(result["queries"], 2)
        self.assertIn("mrr", result)


if __name__ == "__main__":
    unittest.main()
