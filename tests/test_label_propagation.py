import unittest

from label_propagation import propagate_labels


class LabelPropagationTests(unittest.TestCase):
    def setUp(self):
        self.weights = [[0, 1, 0.2, 0], [1, 0, 0.8, 0], [0.2, 0.8, 0, 1], [0, 0, 1, 0]]

    def test_propagates_between_seed_labels(self):
        result = propagate_labels(self.weights, [0, None, None, 1])
        self.assertEqual(result.labels[0], 0)
        self.assertEqual(result.labels[3], 1)
        self.assertGreater(result.probabilities[2], result.probabilities[1])
        self.assertTrue(result.converged)

    def test_known_labels_remain_fixed(self):
        result = propagate_labels(self.weights, [1, None, None, 0], max_iterations=1)
        self.assertEqual(result.probabilities[0], 1.0)
        self.assertEqual(result.probabilities[3], 0.0)
        self.assertEqual(result.iterations, 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            propagate_labels([[0, 1]], [0, None])
        with self.assertRaises(ValueError):
            propagate_labels([[0]], [None])
        with self.assertRaises(ValueError):
            propagate_labels([[0]], [2])
        with self.assertRaises(ValueError):
            propagate_labels([[0]], [0], max_iterations=0)


if __name__ == "__main__":
    unittest.main()
