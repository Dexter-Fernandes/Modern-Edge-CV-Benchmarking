import unittest

from edgecvbench.gdino_prompt import chunk_names, merge_chunk_detections, token_spans


class GdinoPromptTest(unittest.TestCase):
    def test_single_chunk(self):
        self.assertEqual(chunk_names([2, 3, 2], max_len=20), [[0, 1, 2]])

    def test_splits_and_covers_all(self):
        counts = [3] * 10
        chunks = chunk_names(counts, max_len=12)  # 2 special + 10 tokens => 3 names per chunk
        self.assertEqual(chunks, [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]])
        for c in chunks:
            self.assertLessEqual(2 + sum(counts[i] for i in c), 12)

    def test_too_long_name(self):
        with self.assertRaises(ValueError):
            chunk_names([30], max_len=20)

    def test_spans(self):
        # "a b ." (3 tokens: 2 name + dot), "c ." (2: 1 name + dot)
        self.assertEqual(token_spans([3, 2], [0, 1]), [(1, 3), (4, 5)])

    def test_merge(self):
        b, s, c = merge_chunk_detections([([[0]], [0.3], [1]), ([[1]], [0.9], [5])])
        self.assertEqual((s, c), ([0.9, 0.3], [5, 1]))


if __name__ == "__main__":
    unittest.main()
